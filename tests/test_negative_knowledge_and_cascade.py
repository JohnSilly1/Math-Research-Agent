from __future__ import annotations

import hashlib
import json

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    CriticIssue,
    CriticReport,
    CriticSeverity,
    FailurePattern,
    FormalProofCandidate,
    Hypothesis,
    LeanCheckResult,
    MathDomain,
    ProblemSpec,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.llm.prompts import hypothesis_generation_prompt
from math_research_agent.llm.schemas import (
    FailurePatternHint,
    HypothesisGenerationContext,
)
from math_research_agent.memory.negative_service import NegativeKnowledgeService
from math_research_agent.memory.schemas import FailurePatternQuery
from math_research_agent.memory.sqlite_negative_store import SQLiteNegativeKnowledgeMemory
from math_research_agent.research.budget_allocator import BudgetAllocator
from math_research_agent.research.claim_parser import ClaimParser


class StubProver:
    name = "stub-prover"

    def propose_proof(self, claim, translation, *, timeout_seconds):
        return FormalProofCandidate(
            proof_term="by omega",
            provider_name=self.name,
            model_name="stub-model",
        )


class StubChecker:
    name = "stub-checker"

    def __init__(self, accepted: bool) -> None:
        self.accepted = accepted
        self.sources: list[str] = []

    def check(self, source: str, *, timeout_seconds: float) -> LeanCheckResult:
        self.sources.append(source)
        return LeanCheckResult(
            accepted=self.accepted,
            return_code=0 if self.accepted else 1,
            stderr="" if self.accepted else "rejected",
            checker_name=self.name,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            command=["lean", "Main.lean"],
        )


def _divisibility_problem() -> ProblemSpec:
    return ProblemSpec(
        original_text="Prove that n^3 - n is divisible by 6 for every integer n.",
        domain=MathDomain.NUMBER_THEORY,
        assumptions=["n is an integer"],
        target_claim="n^3 - n is divisible by 6 for every integer n",
        requested_output="proof",
        recommended_tools=["brute_force", "counterexample_search", "symbolic"],
    )


def _failure_pattern(pattern_id: str = "FP-1") -> FailurePattern:
    return FailurePattern(
        id=pattern_id,
        claim_kind="divisibility",
        domain=MathDomain.NUMBER_THEORY,
        attempted_strategy="Direct structural induction",
        failure_mode="induction_step_unprovable",
        critic_issue_type="universal_from_sample",
        tools_tried=["bounded_integer_testing"],
        why_it_failed="Only sampled evidence was available for a universal claim.",
        avoidance_guidance=(
            "Do not infer a universal result from samples; prefer residue classes."
        ),
        tags=["divisibility", "universal_from_sample"],
        metadata={"source": "test"},
    )


def test_negative_memory_combines_claim_structure_and_vector_similarity() -> None:
    store = SQLiteNegativeKnowledgeMemory(":memory:")
    store.remember_failure(_failure_pattern())
    store.remember_failure(
        FailurePattern(
            id="FP-2",
            claim_kind="polynomial_equation",
            domain=MathDomain.ALGEBRA,
            attempted_strategy="Random substitution",
            failure_mode="no_verified_roots",
            critic_issue_type="no_applicable_evidence",
            why_it_failed="No applicable solver was used.",
            avoidance_guidance="Use a typed algebra solver.",
        )
    )

    matches = store.search_failures(
        FailurePatternQuery(
            text="k^3-k is divisible by 6 for every integer k",
            domain=MathDomain.NUMBER_THEORY,
            claim_kinds=["divisibility"],
            critic_issue_types=["universal_from_sample"],
            required_tags=["divisibility"],
            metadata_equals={"source": "test"},
            top_k=5,
        )
    )

    assert store.count_failures() == 2
    assert [match.pattern.id for match in matches] == ["FP-1"]
    assert matches[0].similarity > 0.0


def test_negative_service_structures_blocking_critic_issue() -> None:
    store = SQLiteNegativeKnowledgeMemory(":memory:")
    service = NegativeKnowledgeService(store)
    problem = _divisibility_problem()
    parsed = ClaimParser().parse(problem.target_claim)
    hypothesis = Hypothesis(
        id="H1",
        claim=problem.target_claim,
        domain=problem.domain,
        proposed_proof_route="Direct structural induction",
        tests_to_run=["bounded_integer_testing"],
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
    )
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.hypotheses.append(hypothesis)
    state.critic_reports.append(
        CriticReport(
            id="C1",
            issues=[
                CriticIssue(
                    id="CI-H1-sampled-only",
                    severity=CriticSeverity.ERROR,
                    message="Only sampled evidence is available; it must not be proof.",
                    hypothesis_id="H1",
                    blocking=True,
                )
            ],
        )
    )

    ids = service.remember_failures(state)
    match = store.search_failures(
        FailurePatternQuery(
            text=problem.target_claim,
            domain=MathDomain.NUMBER_THEORY,
            claim_kinds=["divisibility"],
            top_k=1,
        )
    )[0]

    assert len(ids) == 1
    assert match.pattern.critic_issue_type == "universal_from_sample"
    assert match.pattern.failure_mode == "insufficient_universal_justification"
    assert "universal result from samples" in match.pattern.avoidance_guidance
    assert match.pattern.metadata["negative_memory_is_evidence"] is False


def test_nonblocking_critic_note_is_not_persisted_as_failure() -> None:
    store = SQLiteNegativeKnowledgeMemory(":memory:")
    service = NegativeKnowledgeService(store)
    problem = _divisibility_problem()
    parsed = ClaimParser().parse(problem.target_claim)
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.hypotheses.append(
        Hypothesis(
            id="H1",
            claim=problem.target_claim,
            domain=problem.domain,
            proposed_proof_route="Residue classes",
            metadata={"parsed_claim": parsed.model_dump(mode="json")},
        )
    )
    state.critic_reports.append(
        CriticReport(
            id="C1",
            issues=[
                CriticIssue(
                    id="CI-H1-note",
                    severity=CriticSeverity.INFO,
                    message="Symbolic support is not formal proof.",
                    hypothesis_id="H1",
                    blocking=False,
                )
            ],
        )
    )

    assert service.remember_failures(state) == []
    assert store.count_failures() == 0


def test_negative_examples_are_structured_prompt_priors() -> None:
    context = HypothesisGenerationContext(
        agent_id="agent-1",
        role="falsifier",
        focus="Avoid repeated failed routes.",
        negative_hints=[
            FailurePatternHint(
                pattern_id="FP-1",
                claim_kind="divisibility",
                attempted_strategy="Direct induction",
                failure_mode="induction_step_unprovable",
                critic_issue_type="universal_from_sample",
                tools_tried=["bounded_integer_testing"],
                why_it_failed="Samples did not justify the universal claim.",
                avoidance_guidance="Prefer residue classes or symbolic factorization.",
                similarity=0.91,
            )
        ],
    )

    payload = json.loads(
        hypothesis_generation_prompt(
            _divisibility_problem(),
            minimum=3,
            maximum=5,
            context=context,
        )
    )

    hint = payload["input"]["generation_context"]["negative_hints"][0]
    assert hint["pattern_id"] == "FP-1"
    assert hint["avoidance_guidance"].startswith("Prefer residue")
    assert any("not evidence" in item.lower() for item in payload["constraints"])


def test_cascade_orders_cheap_checks_before_symbolic_and_accounts_units() -> None:
    agent = MathResearchAgent(
        AgentConfig(
            verification_cascade_enabled=True,
            compute_budget_units=50,
        )
    )

    report = agent.run(_divisibility_problem().original_text)

    assert [experiment.input_data["request_name"] for experiment in report.experiments] == [
        "counterexample_search",
        "bounded_integer_testing",
        "symbolic_factorization",
    ]
    assert report.compute_budget.spent_units == 28
    assert report.compute_budget.remaining_units == 22
    assert report.verification_level == VerificationLevel.SYMBOLIC
    assert report.hypotheses[0].confidence == 0.78
    assert all(
        experiment.verification_level != VerificationLevel.BOUNDED_EXHAUSTIVE
        for experiment in report.experiments
    )


def test_cascade_early_exits_on_gatekeeper_validated_counterexample() -> None:
    agent = MathResearchAgent(
        AgentConfig(
            verification_cascade_enabled=True,
            compute_budget_units=50,
        )
    )

    report = agent.run("Find a counterexample to all odd numbers are prime.")

    assert report.claim_verdict == ClaimVerdict.REFUTED
    assert len(report.experiments) == 1
    assert report.experiments[0].input_data["request_name"] == "counterexample_search"
    assert report.compute_budget.spent_units == 3
    assert report.hypotheses[0].confidence == 0.0


def test_compute_budget_is_a_hard_cap_and_blocks_critic_and_formal() -> None:
    agent = MathResearchAgent(
        AgentConfig(
            verification_cascade_enabled=True,
            compute_budget_units=6,
            formal_enabled=True,
        ),
        formal_prover=StubProver(),
        lean_checker=StubChecker(accepted=True),
    )

    report = agent.run(_divisibility_problem().original_text)

    assert report.compute_budget.spent_units == 6
    assert report.compute_budget.remaining_units == 0
    assert [experiment.input_data["request_name"] for experiment in report.experiments] == [
        "counterexample_search",
        "bounded_integer_testing",
    ]
    assert all(experiment.formal_attempt is None for experiment in report.experiments)
    assert any(
        issue.blocking and "compute budget was exhausted" in issue.message
        for critic_report in report.critic_reports
        for issue in critic_report.issues
    )
    assert report.run_metrics.stop_reason.value == "compute_budget_exhausted"


def test_formal_stage_runs_only_after_symbolic_and_clean_critic_gate() -> None:
    checker = StubChecker(accepted=True)
    agent = MathResearchAgent(
        AgentConfig(
            verification_cascade_enabled=True,
            compute_budget_units=128,
            formal_enabled=True,
        ),
        formal_prover=StubProver(),
        lean_checker=checker,
    )

    report = agent.run(_divisibility_problem().original_text)

    assert [experiment.input_data["request_name"] for experiment in report.experiments] == [
        "counterexample_search",
        "bounded_integer_testing",
        "symbolic_factorization",
        "formal_proof",
    ]
    assert report.compute_budget.spent_units == 128
    assert report.claim_verdict == ClaimVerdict.PROVEN
    assert report.verification_level == VerificationLevel.FORMAL
    assert checker.sources
    state = agent.last_state
    assert state is not None
    event_names = [event["event_type"] for event in state.event_log]
    assert event_names.index("formal_critic_gate_completed") < max(
        index
        for index, event in enumerate(state.event_log)
        if event["event_type"] == "tool_call_logged"
        and event["payload"]["tool_name"] == "lean4_formal_prover"
    )


def test_rejected_formal_attempt_preserves_symbolic_support_without_promotion() -> None:
    agent = MathResearchAgent(
        AgentConfig(
            verification_cascade_enabled=True,
            compute_budget_units=128,
            formal_enabled=True,
        ),
        formal_prover=StubProver(),
        lean_checker=StubChecker(accepted=False),
    )

    report = agent.run(_divisibility_problem().original_text)

    assert report.claim_verdict == ClaimVerdict.SUPPORTED
    assert report.verification_level == VerificationLevel.SYMBOLIC
    formal = report.experiments[-1]
    assert formal.status.value == "formal_rejected"
    assert formal.verification_level == VerificationLevel.UNCHECKED
    assert report.hypotheses[0].confidence == 0.76


def test_ucb_explores_an_unpulled_competing_hypothesis() -> None:
    config = AgentConfig(
        verification_cascade_enabled=True,
        budget_exploration_epsilon=0.0,
        budget_ucb_coefficient=1.0,
    )
    allocator = BudgetAllocator(config)
    parsed = ClaimParser().parse(_divisibility_problem().target_claim)
    hypotheses = [
        Hypothesis(
            id=f"H{index}",
            claim=_divisibility_problem().target_claim,
            domain=MathDomain.NUMBER_THEORY,
            tests_to_run=["counterexample_search"],
            metadata={"parsed_claim": parsed.model_dump(mode="json")},
        )
        for index in (1, 2)
    ]

    first = allocator.allocate_one(
        hypotheses,
        available_units=10,
        iteration=0,
        decision_index=0,
    ).actions[0]
    second = allocator.allocate_one(
        hypotheses,
        available_units=10,
        iteration=0,
        decision_index=1,
    ).actions[0]

    assert first.hypothesis_id != second.hypothesis_id
    assert second.ucb_bonus > 0.0


def test_negative_knowledge_is_recalled_between_runs_as_prior_only() -> None:
    store = SQLiteNegativeKnowledgeMemory(":memory:")
    config = AgentConfig(negative_knowledge_enabled=True)
    first = MathResearchAgent(config, negative_knowledge_memory=store)
    first_report = first.run("Prove that x^2 + 1 = 0.")

    assert first_report.run_metrics.negative_patterns_written >= 1
    assert store.count_failures() >= 1

    second = MathResearchAgent(config, negative_knowledge_memory=store)
    second_report = second.run("Prove that y^2 + 1 = 0.")
    state = second.last_state

    assert state is not None
    assert state.failure_pattern_matches
    assert second_report.hypotheses[0].metadata["failure_pattern_ids"]
    assert second_report.hypotheses[0].metadata["negative_memory_is_evidence"] is False
    assert second_report.verification_level == VerificationLevel.UNCHECKED
    assert second_report.claim_verdict == ClaimVerdict.UNRESOLVED


def test_cascade_transitions_are_mirrored_to_audit_chain() -> None:
    from math_research_agent.audit.hash_chain import HashChainAuditLogger

    logger = HashChainAuditLogger()
    agent = MathResearchAgent(
        AgentConfig(verification_cascade_enabled=True, compute_budget_units=50),
        audit_logger=logger,
    )

    agent.run(_divisibility_problem().original_text)

    assert logger.verify().valid is True
    event_types = {record.event_type for record in logger.records}
    assert "compute_budget_initialized" in event_types
    assert "verification_budget_allocated" in event_types
    assert "compute_budget_spent" in event_types
    assert "formal_critic_gate_completed" in event_types
