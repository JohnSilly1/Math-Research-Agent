from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from math_research_agent.core.schemas import StrictBaseModel, VerificationLevel


class FrontierNodeStatus(StrEnum):
    OPEN = "open"
    PROVED = "proved"
    REFUTED = "refuted"
    SURVIVED = "survived"
    DEFERRED = "deferred"
    BLOCKED = "blocked"
    UNSUPPORTED = "unsupported"
    ERROR = "error"


class FrontierEdgeKind(StrEnum):
    REQUIRES = "requires"
    SUPPORTS = "supports"
    ALTERNATIVE = "alternative"
    GENERALIZES = "generalizes"
    STRENGTHENS = "strengthens"
    ANALOGY_SUGGESTS = "analogy_suggests"


class OpenProblemActionType(StrEnum):
    ATTEMPT_PROOF = "attempt_proof"
    ATTEMPT_REFUTATION = "attempt_refutation"
    INVENT_SUBLEMMA = "invent_sublemma"
    PUSH_BOUNDARY = "push_boundary"
    FIND_ANALOGY = "find_analogy"
    FORCE_NECESSITY = "force_necessity"


class OpenProblemDefinition(StrictBaseModel):
    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.:-]+$")
    title: str = Field(min_length=1, max_length=1_000)
    statement: str = Field(min_length=1, max_length=50_000)
    domain: str = Field(min_length=1, max_length=256)
    description: str = Field(default="", max_length=50_000)
    source: str = Field(default="user", max_length=2_000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FrontierNodeRecord(StrictBaseModel):
    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.:-]+$")
    problem_id: str = Field(min_length=1)
    statement: str = Field(min_length=1, max_length=50_000)
    rationale: str = Field(default="", max_length=20_000)
    status: FrontierNodeStatus = FrontierNodeStatus.OPEN
    priority: float = Field(default=0.5, ge=0.0, le=1.0)
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    certificate: dict[str, Any] = Field(default_factory=dict)
    counterexample: dict[str, Any] | None = None
    source: str = Field(default="seed", max_length=256)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str

    @model_validator(mode="after")
    def enforce_epistemic_consistency(self) -> "FrontierNodeRecord":
        if self.status == FrontierNodeStatus.PROVED and self.verification_level < VerificationLevel.SYMBOLIC:
            raise ValueError("A PROVED frontier node requires at least SYMBOLIC verification.")
        if self.status == FrontierNodeStatus.REFUTED and not self.counterexample:
            raise ValueError("A REFUTED frontier node requires a validated counterexample.")
        return self


class FrontierEdgeRecord(StrictBaseModel):
    id: str = Field(min_length=1)
    problem_id: str = Field(min_length=1)
    source_node_id: str = Field(min_length=1)
    target_node_id: str = Field(min_length=1)
    kind: FrontierEdgeKind
    required: bool = True
    rationale: str = Field(default="", max_length=20_000)
    certificate: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ResearchPlanRecord(StrictBaseModel):
    id: str = Field(min_length=1)
    problem_id: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=1_000)
    node_ids: list[str] = Field(default_factory=list)
    active: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class OpenProblemAction(StrictBaseModel):
    id: str = Field(min_length=1)
    problem_id: str = Field(min_length=1)
    node_id: str = Field(min_length=1)
    action_type: OpenProblemActionType
    label: str = Field(min_length=1, max_length=2_000)
    priority: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OpenProblemActionResult(StrictBaseModel):
    action: OpenProblemAction
    status: FrontierNodeStatus
    reason: str
    node: FrontierNodeRecord | None = None
    created_node_ids: list[str] = Field(default_factory=list)
    certificate: dict[str, Any] = Field(default_factory=dict)
    counterexample: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class NecessityStatus(StrEnum):
    LOGICAL_CONSEQUENCE = "logical_consequence"
    CURRENT_PLAN_BOTTLENECK = "current_plan_bottleneck"
    ALTERNATIVE_VERIFIED = "alternative_verified"
    REFUTED = "refuted"
    UNKNOWN = "unknown"


class NecessityReport(StrictBaseModel):
    problem_id: str
    lemma_node_id: str
    status: NecessityStatus
    reason: str
    implication_certificate: dict[str, Any] = Field(default_factory=dict)
    alternative_plan_ids: list[str] = Field(default_factory=list)
    active_plan_ids: list[str] = Field(default_factory=list)
    mathematical_necessity_proved: bool = False
    structural_necessity_only: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
