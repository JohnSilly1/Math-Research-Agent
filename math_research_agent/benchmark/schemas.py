from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from math_research_agent.core.schemas import (
    ClaimVerdict,
    SemanticConventions,
    StrictBaseModel,
    VerificationLevel,
    utc_now,
)


EvaluationMode = Literal["scored", "telemetry_only"]


class BenchmarkCase(StrictBaseModel):
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    split: str = "test"
    problem_text: str = Field(min_length=1)
    semantic_conventions: SemanticConventions = Field(default_factory=SemanticConventions)
    expected_verdict: ClaimVerdict | None = None
    expected_level: VerificationLevel = VerificationLevel.UNCHECKED
    evaluation_mode: EvaluationMode | None = None
    lean_file: str | None = None
    theorem_name: str | None = None
    lean_statement: str | None = None
    lean_imports: list[str] = Field(default_factory=lambda: ["Mathlib"])
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def resolved_evaluation_mode(self) -> EvaluationMode:
        explicit = self.evaluation_mode
        if explicit is not None:
            return explicit
        metadata_mode = self.metadata.get("evaluation_mode")
        if metadata_mode == "telemetry_only":
            return "telemetry_only"
        return "scored"

    @property
    def is_scored(self) -> bool:
        return self.resolved_evaluation_mode == "scored"


class BenchmarkAttemptResult(StrictBaseModel):
    attempt_index: int = Field(ge=1)
    scored: bool = True
    observed_level: VerificationLevel
    observed_verdict: ClaimVerdict
    level_requirement_met: bool | None = None
    verdict_requirement_met: bool | None = None
    passed: bool | None = None
    elapsed_ms: float = Field(ge=0.0)
    compute_units_spent: int = Field(default=0, ge=0)
    formal_attempted: bool = False
    llm_calls: int = Field(default=0, ge=0)
    llm_api_requests: int = Field(default=0, ge=0)
    llm_prompt_tokens: int = Field(default=0, ge=0)
    llm_completion_tokens: int = Field(default=0, ge=0)
    llm_reasoning_tokens: int = Field(default=0, ge=0)
    llm_cached_prompt_tokens: int = Field(default=0, ge=0)
    llm_total_tokens: int = Field(default=0, ge=0)
    proof_search_supported: bool | None = None
    proof_search_outcome: str | None = None
    stop_reason: str | None = None
    final_answer: str | None = None
    known_gaps: list[str] = Field(default_factory=list)
    agent_report: dict[str, Any] | None = None
    agent_markdown: str | None = None
    error: str | None = None


class BenchmarkCaseResult(StrictBaseModel):
    case_id: str
    source: str
    problem_text: str
    semantic_conventions: SemanticConventions = Field(default_factory=SemanticConventions)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    evaluation_mode: EvaluationMode = "scored"
    scored: bool = True
    expected_level: VerificationLevel
    expected_verdict: ClaimVerdict | None = None
    observed_level: VerificationLevel
    observed_verdict: ClaimVerdict
    level_requirement_met: bool | None = None
    verdict_requirement_met: bool | None = None
    passed: bool | None = None
    elapsed_ms: float = Field(ge=0.0)
    compute_units_spent: int = Field(default=0, ge=0)
    formal_attempted: bool = False
    attempts_requested: int = Field(default=1, ge=1)
    attempts_completed: int = Field(default=1, ge=0)
    passed_attempts: int = Field(default=0, ge=0)
    success_at_k: bool | None = None
    llm_calls: int = Field(default=0, ge=0)
    llm_api_requests: int = Field(default=0, ge=0)
    llm_prompt_tokens: int = Field(default=0, ge=0)
    llm_completion_tokens: int = Field(default=0, ge=0)
    llm_reasoning_tokens: int = Field(default=0, ge=0)
    llm_cached_prompt_tokens: int = Field(default=0, ge=0)
    llm_total_tokens: int = Field(default=0, ge=0)
    attempts: list[BenchmarkAttemptResult] = Field(default_factory=list)
    error: str | None = None


class VerificationLevelMetrics(StrictBaseModel):
    level: VerificationLevel
    eligible_cases: int = Field(default=0, ge=0)
    attempted_cases: int = Field(default=0, ge=0)
    passed_cases: int = Field(default=0, ge=0)
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    total_attempts: int = Field(default=0, ge=0)
    passed_attempts: int = Field(default=0, ge=0)
    attempt_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    total_compute_units: int = Field(default=0, ge=0)
    mean_compute_units: float | None = Field(default=None, ge=0.0)
    total_llm_api_requests: int = Field(default=0, ge=0)
    total_llm_tokens: int = Field(default=0, ge=0)
    total_reasoning_tokens: int = Field(default=0, ge=0)


class BenchmarkReport(StrictBaseModel):
    benchmark_name: str
    created_at: datetime = Field(default_factory=utc_now)
    case_count: int = Field(ge=0)
    scored_case_count: int = Field(default=0, ge=0)
    telemetry_case_count: int = Field(default=0, ge=0)
    attempts_per_case: int = Field(default=1, ge=1)
    mode: str = "agent"
    source_counts: dict[str, int] = Field(default_factory=dict)
    observed_level_counts: dict[str, int] = Field(default_factory=dict)
    level_metrics: dict[str, VerificationLevelMetrics] = Field(default_factory=dict)
    cases: list[BenchmarkCaseResult] = Field(default_factory=list)
    run_configuration: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
