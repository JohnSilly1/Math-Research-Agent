from __future__ import annotations

from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProblemTaskKind(StrEnum):
    PROVE = "prove"
    FIND_ALL = "find_all"
    OPTIMIZE_MIN = "optimize_min"
    OPTIMIZE_MAX = "optimize_max"
    FUNCTIONAL_EQUATION = "functional_equation"
    SOLVE_EQUATION = "solve_equation"
    CLASSIFY = "classify"
    UNKNOWN = "unknown"


class SideConditionSemantics(StrEnum):
    EXPLICIT = "explicit"
    AMBIGUOUS = "ambiguous"


class LinearFunctionConvention(StrEnum):
    THROUGH_ORIGIN = "through_origin"
    AFFINE_DEGREE_AT_MOST_ONE = "affine_degree_at_most_one"


class QuotientConvention(StrEnum):
    FLOOR_INTEGER = "floor_integer"
    REAL_DIVISION = "real_division"


class EqualitySide(StrEnum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"


class SemanticConventions(StrictBaseModel):
    linear_function: LinearFunctionConvention | None = None
    quotient: QuotientConvention | None = None
    target_equality_integer_side: EqualitySide | None = None


class SideConditionContract(StrictBaseModel):
    kind: str = Field(min_length=1)
    source_text: str = Field(min_length=1)
    semantics: SideConditionSemantics = SideConditionSemantics.EXPLICIT
    interpretation: str | None = None
    alternatives: list[str] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class ResearchContract(StrictBaseModel):
    task_kind: ProblemTaskKind
    requires_concrete_answer: bool = False
    candidate_shape: str = "declarative mathematical claim"
    required_obligations: list[str] = Field(default_factory=list)
    search_variables: list[str] = Field(default_factory=list)
    target_function: str | None = None
    objective_direction: str | None = None
    side_conditions: list[SideConditionContract] = Field(default_factory=list)
    source: str = "deterministic_decomposer"
    diagnostics: list[str] = Field(default_factory=list)


class TypedCandidateRepresentation(StrEnum):
    INTEGER_SET = "integer_set"
    FORMULA = "formula"
    FUNCTION_FAMILY_SET = "function_family_set"
    STRUCTURED_CLASSIFICATION = "structured_classification"


class TypedFunctionFamily(StrictBaseModel):
    function_name: str = Field(min_length=1)
    variable: str = Field(min_length=1)
    raw_expression: str = Field(min_length=1)
    expression: str = Field(min_length=1)
    canonical_expression: str = Field(min_length=1)
    parameters: list[str] = Field(default_factory=list)
    parameter_constraints: list[str] = Field(default_factory=list)
    canonical_constraints: list[str] = Field(default_factory=list)
    polynomial_degree: int | None = Field(default=None, ge=0)
    family_kind: str = Field(min_length=1)


class TypedCandidate(StrictBaseModel):
    version: str = "typed-candidate-v3"
    task_kind: ProblemTaskKind
    representation: TypedCandidateRepresentation
    candidate_kind: str = ""
    raw_answer: str = Field(min_length=1)
    source_digest: str = Field(min_length=64, max_length=64)
    integer_values: list[int] = Field(default_factory=list)
    formula_expression: str | None = None
    canonical_formula: str | None = None
    formula_variables: list[str] = Field(default_factory=list)
    families: list[TypedFunctionFamily] = Field(default_factory=list)
    structured_data: dict[str, Any] = Field(default_factory=dict)
    canonical_payload: dict[str, Any] = Field(default_factory=dict)
    parse_diagnostics: list[str] = Field(default_factory=list)


class MathDomain(StrEnum):
    ALGEBRA = "algebra"
    NUMBER_THEORY = "number_theory"
    INEQUALITY = "inequality"
    SEQUENCES = "sequences"
    COMBINATORICS = "combinatorics"
    UNKNOWN = "unknown"


class ProblemSpec(StrictBaseModel):
    original_text: str = Field(min_length=1)
    task_kind: ProblemTaskKind = ProblemTaskKind.UNKNOWN
    research_contract: ResearchContract | None = None
    semantic_conventions: SemanticConventions = Field(default_factory=SemanticConventions)
    domain: MathDomain
    objects: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    target_claim: str = Field(min_length=1)
    requested_output: str = "proof"
    recommended_tools: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)


class Strategy(StrictBaseModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    domain: MathDomain
    tools: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExperimentStatus(StrEnum):
    PENDING = "pending"
    SKIPPED = "skipped"
    UNSUPPORTED = "unsupported"
    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"
    COUNTEREXAMPLE_FOUND = "counterexample_found"
    SYMBOLIC_SUPPORT = "symbolic_support"
    FORMAL_ACCEPTED = "formal_accepted"
    FORMAL_REJECTED = "formal_rejected"


class VerificationLevel(IntEnum):
    UNCHECKED = 0
    LLM_ONLY = 1
    SAMPLED_TESTS = 2
    BOUNDED_EXHAUSTIVE = 3
    SYMBOLIC = 4
    FORMAL = 5


class AbsenceClosureStatus(StrEnum):
    DISABLED = "disabled"
    UNSUPPORTED = "unsupported"
    OPEN = "open"
    PARTIAL = "partial"
    CLOSED_SYMBOLIC = "closed_symbolic"
    CLOSED_FORMAL = "closed_formal"
    CANDIDATE_REFUTED = "candidate_refuted"
    ERROR = "error"


class InvariantMiningStatus(StrEnum):
    APPLIED = "applied"
    SKIPPED = "skipped"
    ERROR = "error"


class ClosureBackendStatus(StrEnum):
    CLOSED = "closed"
    NOT_CLOSED = "not_closed"
    UNSUPPORTED = "unsupported"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    ERROR = "error"


class ClosureBackendDiagnostic(StrictBaseModel):
    backend: str = Field(min_length=1)
    status: ClosureBackendStatus
    exact: bool = False
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    reason: str = Field(min_length=1)
    certificate: dict[str, Any] = Field(default_factory=dict)


class DevilAttackVector(StrEnum):
    QUANTIFIER_SCOPE = "quantifier_scope"
    DOMAIN_ESCAPE = "domain_escape"
    BOUNDARY_OR_DEGENERATE = "boundary_or_degenerate"
    ALTERNATIVE_STRUCTURE = "alternative_structure"
    BETTER_EXTREMIZER = "better_extremizer"
    HIDDEN_REGULARITY = "hidden_regularity"


class AbsenceInvariant(StrictBaseModel):
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    derivation: str = Field(min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    certificate: dict[str, Any] = Field(default_factory=dict)


class InvariantMiningDiagnostic(StrictBaseModel):
    operator: str = Field(min_length=1)
    status: InvariantMiningStatus
    produced_count: int = Field(default=0, ge=0)
    reason: str = Field(min_length=1)
    elapsed_ms: float = Field(default=0.0, ge=0.0)


class DevilAdvocateArgument(StrictBaseModel):
    id: str = Field(min_length=1)
    target_claim: str = Field(min_length=1)
    attack_vector: DevilAttackVector
    attack_hypothesis: str = Field(min_length=1)
    refutation_obligation: str = Field(min_length=1)
    source: str = "heuristic"
    exhaustive_partition: bool = False


class AttackResolution(StrictBaseModel):
    attack_id: str = Field(min_length=1)
    status: str = Field(pattern="^(refuted|survived|open|unsupported)$")
    verified: bool = False
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    reason: str = Field(min_length=1)
    certificate: dict[str, Any] = Field(default_factory=dict)


class ConstraintNodeRecord(StrictBaseModel):
    id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    derivation: str = Field(min_length=1)
    depends_on: list[str] = Field(default_factory=list)
    implies: list[str] = Field(default_factory=list)
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    verified: bool = False
    local_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    certificate: dict[str, Any] = Field(default_factory=dict)


class ConstraintEdgeRecord(StrictBaseModel):
    source_id: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    implication: str = Field(min_length=1)
    verified: bool = False
    certificate: dict[str, Any] = Field(default_factory=dict)


class ProofByAbsenceSummary(StrictBaseModel):
    enabled: bool = False
    hypothesis_id: str = Field(min_length=1)
    status: AbsenceClosureStatus = AbsenceClosureStatus.DISABLED
    target_obligations: list[str] = Field(default_factory=list)
    invariants: list[AbsenceInvariant] = Field(default_factory=list)
    mining_diagnostics: list[InvariantMiningDiagnostic] = Field(default_factory=list)
    closure_backend_diagnostics: list[ClosureBackendDiagnostic] = Field(default_factory=list)
    attacks: list[DevilAdvocateArgument] = Field(default_factory=list)
    attack_resolutions: list[AttackResolution] = Field(default_factory=list)
    constraint_nodes: list[ConstraintNodeRecord] = Field(default_factory=list)
    constraint_edges: list[ConstraintEdgeRecord] = Field(default_factory=list)
    proof_dag_node_count: int = Field(default=0, ge=0)
    proof_dag_edge_count: int = Field(default=0, ge=0)
    exact_closure: bool = False
    completeness_verified: bool = False
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    confidence_ceiling: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_attack_enabled: bool = False
    llm_attack_reasoning_effort: str | None = None
    llm_attack_max_tokens: int = Field(default=0, ge=0)
    llm_attack_timeout_seconds: float = Field(default=0.0, ge=0.0)
    llm_attack_attempts: int = Field(default=0, ge=0)
    llm_attack_provider_invocations: int = Field(default=0, ge=0)
    llm_attack_requests: int = Field(default=0, ge=0)
    llm_attack_successful_requests: int = Field(default=0, ge=0)
    llm_attack_failed_requests: int = Field(default=0, ge=0)
    llm_attack_token_exhausted_requests: int = Field(default=0, ge=0)
    llm_attack_error: str | None = None
    reason: str = ""
    certificate: dict[str, Any] = Field(default_factory=dict)


class ClaimVerdict(StrEnum):
    UNRESOLVED = "unresolved"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    PROVEN = "proven"


class LeanTranslation(StrictBaseModel):
    theorem_name: str = Field(min_length=1)
    theorem_statement: str = Field(min_length=1)
    imports: list[str] = Field(default_factory=lambda: ["Mathlib"])
    translator: str = Field(min_length=1)
    source_claim: str = Field(min_length=1)


class FormalProofCandidate(StrictBaseModel):
    proof_term: str = Field(min_length=1)
    provider_name: str = Field(min_length=1)
    model_name: str | None = None
    raw_response_digest: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LeanCheckResult(StrictBaseModel):
    accepted: bool
    return_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = Field(default=0.0, ge=0.0)
    checker_name: str = Field(min_length=1)
    lean_version: str | None = None
    source_sha256: str = Field(min_length=64, max_length=64)
    command: list[str] = Field(default_factory=list)


class FormalAttempt(StrictBaseModel):
    translation: LeanTranslation
    candidate: FormalProofCandidate
    checker: LeanCheckResult
    assembled_lean_source: str = Field(min_length=1)
    accepted_by_lean: bool


class ExperimentResult(StrictBaseModel):
    id: str = Field(min_length=1)
    hypothesis_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    status: ExperimentStatus
    score_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    input_data: dict[str, Any] = Field(default_factory=dict)
    output_data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    counterexample: dict[str, Any] | None = None
    formal_attempt: FormalAttempt | None = None
    notes: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class VerifierResult(StrictBaseModel):
    id: str = Field(min_length=1)
    hypothesis_id: str = Field(min_length=1)
    level: VerificationLevel
    supports_claim: bool
    proof_available: bool = False
    reason: str = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)
    experiment_ids: list[str] = Field(default_factory=list)
    score_delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    created_at: datetime = Field(default_factory=utc_now)


class HypothesisStatus(StrEnum):
    PROPOSED = "proposed"
    TESTING = "testing"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    DEPRECATED = "deprecated"
    PROVEN = "proven"


class Hypothesis(StrictBaseModel):
    id: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    candidate_answer: str | None = None
    candidate_kind: str | None = None
    proof_obligations: list[str] = Field(default_factory=list)
    witness: str | None = None
    domain: MathDomain
    assumptions: list[str] = Field(default_factory=list)
    expected_consequences: list[str] = Field(default_factory=list)
    proposed_proof_route: str = ""
    tests_to_run: list[str] = Field(default_factory=list)
    status: HypothesisStatus = HypothesisStatus.PROPOSED
    confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    score_history: list[float] = Field(default_factory=list)
    evidence_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    experiments: list[ExperimentResult] = Field(default_factory=list)
    verifier_results: list[VerifierResult] = Field(default_factory=list)
    counterexamples: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CriticSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class CriticIssue(StrictBaseModel):
    id: str = Field(min_length=1)
    severity: CriticSeverity
    message: str = Field(min_length=1)
    hypothesis_id: str | None = None
    blocking: bool = False
    suggested_fix: str = ""


class CriticReport(StrictBaseModel):
    id: str = Field(min_length=1)
    issues: list[CriticIssue] = Field(default_factory=list)
    summary: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class ArenaStanding(StrictBaseModel):
    rank: int = Field(ge=1)
    hypothesis_id: str = Field(min_length=1)
    status: HypothesisStatus
    effective_score: float
    effective_evidence: float = Field(ge=0.0)
    adaptive_margin: float = Field(ge=0.0)
    max_verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    blocking_issue_count: int = Field(default=0, ge=0)


class CompetitionRound(StrictBaseModel):
    round_index: int = Field(ge=0)
    leader_hypothesis_id: str | None = None
    standings: list[ArenaStanding] = Field(default_factory=list)
    deprecated_hypothesis_ids: list[str] = Field(default_factory=list)
    note: str = (
        "Ranking compares evidence-adjusted research candidates; it does not assign truth."
    )
    created_at: datetime = Field(default_factory=utc_now)


class SwarmAgentStatus(StrEnum):
    COMPLETED = "completed"
    FALLBACK = "fallback"
    ERROR = "error"
    TIMEOUT = "timeout"


class SwarmAgentRun(StrictBaseModel):
    agent_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    status: SwarmAgentStatus
    hypothesis_ids: list[str] = Field(default_factory=list)
    llm_calls: int = Field(default=0, ge=0)
    validation_errors: list[str] = Field(default_factory=list)
    llm_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    duration_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None


class SwarmSummary(StrictBaseModel):
    enabled: bool = False
    requested_agents: int = Field(default=0, ge=0)
    completed_agents: int = Field(default=0, ge=0)
    generated_candidates: int = Field(default=0, ge=0)
    deduplicated_candidates: int = Field(default=0, ge=0)
    wall_time_ms: float = Field(default=0.0, ge=0.0)
    max_concurrent_observed: int = Field(default=0, ge=0)
    timeout_seconds: float = Field(default=0.0, ge=0.0)
    deadline_exceeded: bool = False
    late_completed_agents: int = Field(default=0, ge=0)
    background_calls_prevented: bool = True
    agent_runs: list[SwarmAgentRun] = Field(default_factory=list)


class StrategyMemoryRecord(StrictBaseModel):
    id: str = Field(min_length=1)
    problem_text: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    domain: MathDomain
    strategy_name: str = Field(min_length=1)
    strategy_description: str = Field(min_length=1)
    tools: list[str] = Field(default_factory=list)
    verification_level: VerificationLevel
    claim_verdict: ClaimVerdict
    tags: list[str] = Field(default_factory=list)
    source_hypothesis_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class StrategyMemoryMatch(StrictBaseModel):
    record: StrategyMemoryRecord
    similarity: float = Field(ge=-1.0, le=1.0)




class FailurePattern(StrictBaseModel):
    id: str = Field(min_length=1)
    claim_kind: str = Field(min_length=1)
    domain: MathDomain
    attempted_strategy: str = Field(min_length=1)
    failure_mode: str = Field(min_length=1)
    critic_issue_type: str = Field(min_length=1)
    tools_tried: list[str] = Field(default_factory=list)
    why_it_failed: str = Field(min_length=1)
    avoidance_guidance: str = Field(min_length=1)
    source_hypothesis_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class FailurePatternMatch(StrictBaseModel):
    pattern: FailurePattern
    similarity: float = Field(ge=-1.0, le=1.0)


class VerificationAction(StrictBaseModel):
    hypothesis_id: str = Field(min_length=1)
    request_name: str = Field(min_length=1)
    from_level: VerificationLevel
    target_level: VerificationLevel
    estimated_cost: int = Field(ge=1)
    allocated_units: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)
    expected_value_of_information: float = Field(ge=0.0, le=0.25)
    priority_score: float
    ucb_bonus: float = Field(default=0.0, ge=0.0)
    exploration: bool = False
    reason: str = Field(min_length=1)


class BudgetAllocationRound(StrictBaseModel):
    iteration: int = Field(ge=0)
    decision_index: int = Field(ge=0)
    available_before: int = Field(ge=0)
    actions: list[VerificationAction] = Field(default_factory=list)
    skipped_hypothesis_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ComputeLedgerEntry(StrictBaseModel):
    sequence: int = Field(ge=1)
    hypothesis_id: str | None = None
    stage: str = Field(min_length=1)
    units: int = Field(ge=0)
    status: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class ComputeBudgetSummary(StrictBaseModel):
    enabled: bool = False
    total_units: int = Field(default=0, ge=0)
    spent_units: int = Field(default=0, ge=0)
    remaining_units: int = Field(default=0, ge=0)
    entries: list[ComputeLedgerEntry] = Field(default_factory=list)




class ProofSearchMode(StrEnum):
    SINGLE = "single"
    DUAL = "dual"
    HIERARCHICAL = "hierarchical"
    HIERARCHICAL_DUAL = "hierarchical-dual"


class ProofSearchOutcome(StrEnum):
    DISABLED = "disabled"
    UNSUPPORTED = "unsupported"
    OPEN = "open"
    SYMBOLIC_PROOF = "symbolic_proof"
    COUNTEREXAMPLE = "counterexample"
    DEAD_END = "dead_end"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TIMEOUT = "timeout"
    ERROR = "error"


class ProofSearchStep(StrictBaseModel):
    index: int = Field(ge=0)
    action: str = Field(min_length=1)
    label: str = Field(min_length=1)
    legal_actions: list[str] = Field(default_factory=list)
    source_state: str = Field(min_length=1)
    target_state: str = Field(min_length=1)
    verified: bool = False
    outcome: str = Field(min_length=1)
    reason: str = ""


class ProofSearchSubgoalSummary(StrictBaseModel):
    id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    required: bool = True
    invented: bool = False
    outcome: str = Field(min_length=1)
    iterations: int = Field(default=0, ge=0)
    node_count: int = Field(default=0, ge=0)
    edge_count: int = Field(default=0, ge=0)
    reason: str = ""
    certificate: dict[str, Any] = Field(default_factory=dict)
    dual_metadata: dict[str, Any] = Field(default_factory=dict)


class ProofSearchSummary(StrictBaseModel):
    enabled: bool = False
    supported: bool = False
    mode: ProofSearchMode = ProofSearchMode.SINGLE
    outcome: ProofSearchOutcome = ProofSearchOutcome.DISABLED
    iterations: int = Field(default=0, ge=0)
    node_count: int = Field(default=0, ge=0)
    edge_count: int = Field(default=0, ge=0)
    refutation_iterations: int = Field(default=0, ge=0)
    refutation_node_count: int = Field(default=0, ge=0)
    refutation_edge_count: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    steps: list[ProofSearchStep] = Field(default_factory=list)
    subgoals: list[ProofSearchSubgoalSummary] = Field(default_factory=list)
    revisions: int = Field(default=0, ge=0)
    invented_lemma_count: int = Field(default=0, ge=0)
    admitted_invented_lemma_count: int = Field(default=0, ge=0)
    killed_proof_node_count: int = Field(default=0, ge=0)
    exchange_events: list[dict[str, Any]] = Field(default_factory=list)
    personal_mathlib_writes: int = Field(default=0, ge=0)
    certificate: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class RunStopReason(StrEnum):
    LINEAR_FALLBACK_COMPLETE = "linear_fallback_complete"
    NO_BLOCKING_ISSUES = "no_blocking_issues"
    CLAIM_REFUTED = "claim_refuted"
    FORMAL_PROOF_ACCEPTED = "formal_proof_accepted"
    MAX_ITERATIONS = "max_iterations"
    EXPERIMENT_BUDGET_EXHAUSTED = "experiment_budget_exhausted"
    COMPUTE_BUDGET_EXHAUSTED = "compute_budget_exhausted"
    TIME_BUDGET_EXHAUSTED = "time_budget_exhausted"
    NO_REVISION_AVAILABLE = "no_revision_available"
    DUPLICATE_REVISION = "duplicate_revision"
    EVIDENCE_FRONTIER_SATURATED = "evidence_frontier_saturated"
    NO_EXECUTABLE_HYPOTHESIS = "no_executable_hypothesis"
    ZERO_EVIDENCE = "zero_evidence"
    UNSUPPORTED_CLAIM_FAMILY = "unsupported_claim_family"
    SWARM_TIMEOUT = "swarm_timeout"


class IterationRecord(StrictBaseModel):
    iteration: int = Field(ge=0)
    hypothesis_ids: list[str] = Field(default_factory=list)
    experiment_ids: list[str] = Field(default_factory=list)
    critic_report_id: str | None = None
    blocking_issue_count: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0.0)


class RunMetrics(StrictBaseModel):
    iterations_completed: int = Field(default=0, ge=0)
    evidence_records: int = Field(default=0, ge=0)
    experiments_run: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    evidence_cache_hits: int = Field(default=0, ge=0)
    semantic_candidates_merged: int = Field(default=0, ge=0)
    derived_evidence_results: int = Field(default=0, ge=0)
    cross_candidate_refutations: int = Field(default=0, ge=0)
    proof_by_absence_runs: int = Field(default=0, ge=0)
    proof_by_absence_invariants: int = Field(default=0, ge=0)
    proof_by_absence_attacks: int = Field(default=0, ge=0)
    proof_by_absence_closed: int = Field(default=0, ge=0)
    proof_by_absence_closure_backend_runs: int = Field(default=0, ge=0)
    proof_by_absence_closure_backend_closed: int = Field(default=0, ge=0)
    proof_by_absence_closure_backend_timeouts: int = Field(default=0, ge=0)
    proof_by_absence_closure_backend_errors: int = Field(default=0, ge=0)
    proof_by_absence_closure_backend_unavailable: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    llm_api_requests: int = Field(default=0, ge=0)
    llm_prompt_tokens: int = Field(default=0, ge=0)
    llm_completion_tokens: int = Field(default=0, ge=0)
    llm_reasoning_tokens: int = Field(default=0, ge=0)
    llm_cached_prompt_tokens: int = Field(default=0, ge=0)
    llm_total_tokens: int = Field(default=0, ge=0)
    llm_provider_name: str | None = None
    llm_model: str | None = None
    swarm_agents_run: int = Field(default=0, ge=0)
    memory_records_written: int = Field(default=0, ge=0)
    negative_patterns_written: int = Field(default=0, ge=0)
    compute_units_spent: int = Field(default=0, ge=0)
    event_count: int = Field(default=0, ge=0)
    audit_records_written: int = Field(default=0, ge=0)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    stop_reason: RunStopReason | None = None


class FinalReport(StrictBaseModel):
    original_problem: str = Field(min_length=1)
    problem_spec: ProblemSpec
    strategies: list[Strategy] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    experiments: list[ExperimentResult] = Field(default_factory=list)
    critic_reports: list[CriticReport] = Field(default_factory=list)
    iteration_records: list[IterationRecord] = Field(default_factory=list)
    competition_rounds: list[CompetitionRound] = Field(default_factory=list)
    memory_matches: list[StrategyMemoryMatch] = Field(default_factory=list)
    failure_pattern_matches: list[FailurePatternMatch] = Field(default_factory=list)
    budget_allocations: list[BudgetAllocationRound] = Field(default_factory=list)
    compute_budget: ComputeBudgetSummary = Field(default_factory=ComputeBudgetSummary)
    swarm_summary: SwarmSummary = Field(default_factory=SwarmSummary)
    proof_search_summary: ProofSearchSummary = Field(default_factory=ProofSearchSummary)
    proof_by_absence_summaries: list[ProofByAbsenceSummary] = Field(default_factory=list)
    run_metrics: RunMetrics = Field(default_factory=RunMetrics)
    claim_verdict: ClaimVerdict = ClaimVerdict.UNRESOLVED
    verification_level: VerificationLevel = VerificationLevel.UNCHECKED
    final_answer: str = Field(min_length=1)
    known_gaps: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    candidate_validity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    answer_completeness_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    obligation_confidence: dict[str, float] = Field(default_factory=dict)
    markdown: str = ""
    created_at: datetime = Field(default_factory=utc_now)
