from __future__ import annotations

from pydantic import Field

from math_research_agent.core.schemas import (
    ClaimVerdict,
    MathDomain,
    StrictBaseModel,
    VerificationLevel,
)


class StrategyMemoryQuery(StrictBaseModel):
    text: str = Field(min_length=1)
    domain: MathDomain | None = None
    required_tools: list[str] = Field(default_factory=list)
    required_tags: list[str] = Field(default_factory=list)
    verdicts: list[ClaimVerdict] = Field(default_factory=list)
    min_verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    metadata_equals: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    top_k: int = Field(default=5, ge=1, le=100)
    candidate_limit: int = Field(default=500, ge=1, le=100_000)
    min_similarity: float = Field(default=-1.0, ge=-1.0, le=1.0)


class FailurePatternQuery(StrictBaseModel):
    text: str = Field(min_length=1)
    domain: MathDomain | None = None
    claim_kinds: list[str] = Field(default_factory=list)
    failure_modes: list[str] = Field(default_factory=list)
    critic_issue_types: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    required_tags: list[str] = Field(default_factory=list)
    metadata_equals: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    top_k: int = Field(default=5, ge=1, le=100)
    candidate_limit: int = Field(default=500, ge=1, le=100_000)
    min_similarity: float = Field(default=-1.0, ge=-1.0, le=1.0)
