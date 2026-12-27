from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field

from math_research_agent.core.schemas import StrictBaseModel


class ConjectureKind(StrEnum):
    EXACT_IDENTITY = "exact_identity"
    NUMERIC_COINCIDENCE = "numeric_coincidence"


class ConjectureCandidate(StrictBaseModel):
    id: str = Field(min_length=1)
    kind: ConjectureKind
    expression_left: str = Field(min_length=1)
    expression_right: str = Field(min_length=1)
    normalized_difference: str = Field(min_length=1)
    exact_symbolic_check: bool
    numeric_signature: list[str] = Field(default_factory=list)
    sample_points: list[str] = Field(default_factory=list)
    complexity_left: int = Field(ge=0)
    complexity_right: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    caution: str = (
        "Discovery candidate only. Novelty and theorem status require independent review."
    )


class ConjectureInterpretation(StrictBaseModel):
    is_interesting: bool
    proposed_conjecture: str = ""
    explanation: str = Field(min_length=1)
    likely_known_pattern: str = ""
    required_checks: list[str] = Field(default_factory=list)
