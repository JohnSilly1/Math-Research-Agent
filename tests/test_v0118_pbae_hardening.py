from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from math_research_agent.core.config import AgentConfig
from math_research_agent.core.profiles import apply_architecture_profile, profile_integrity
from math_research_agent.core.schemas import (
    AbsenceClosureStatus,
    DevilAttackVector,
    EqualitySide,
    ExperimentResult,
    ExperimentStatus,
    InvariantMiningStatus,
    QuotientConvention,
    SemanticConventions,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.llm.request_policy import current_llm_request_policy
from math_research_agent.llm.schemas import (
    ConciseDevilAdvocateAttackProposal,
    DevilAdvocateAttackBatch,
    DevilAdvocateAttackProposal,
    HypothesisProposal,
    HypothesisProposalBatch,
    IntegerSetCandidateProposal,
)
from math_research_agent.proof_search.absence import (
    AdversarialSelfDebate,
    ConstraintPropagationGraph,
    InvariantMiner,
    ProofByAbsenceEngine,
)
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata


PILOT_PATH = Path(__file__).parents[1] / "benchmarks" / "imo_canary_3.jsonl"


def _admit(problem, values: list[int], claim: str = "The complete set is explicit."):
    assert problem.research_contract is not None
    proposal = HypothesisProposal(
        claim=claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="hardening test",
        tests_to_run=["candidate_falsification"],
    )
    return HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[proposal]),
        first_id=1,
        source="pbae_hardening_test",
        require_minimum=1,
        context=None,
        structured_candidates=[IntegerSetCandidateProposal(integer_values=values)],
        allow_legacy_text=False,
    )[0]


def _typed(hypothesis):
    typed = typed_candidate_from_metadata(
        hypothesis.metadata,
        candidate_answer=hypothesis.candidate_answer,
        candidate_kind=hypothesis.candidate_kind,
        fallback_claim=hypothesis.claim,
    )
    assert typed is not None
    return typed


def test_maximal_profile_enables_bounded_llm_debate_but_research_stays_cpu_only(
    tmp_path: Path,
) -> None:
    research = apply_architecture_profile(
        AgentConfig(), "research", state_dir=tmp_path / "research"
    )
    maximal = apply_architecture_profile(
        AgentConfig(), "maximal", state_dir=tmp_path / "maximal"
    )

    assert research.proof_by_absence_enabled is True
    assert research.proof_by_absence_llm_attacks_enabled is False
    assert maximal.proof_by_absence_llm_attacks_enabled is True
    assert profile_integrity(research) == (True, [])
    assert profile_integrity(maximal) == (True, [])


def test_floor_quotient_requires_explicit_semantic_convention() -> None:
    case = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[0])
    ambiguous = ProblemAnalyzer().analyze(case["problem_text"])
    explicit = ProblemAnalyzer().analyze(
        case["problem_text"],
        semantic_conventions=SemanticConventions(
            quotient=QuotientConvention.FLOOR_INTEGER,
            target_equality_integer_side=EqualitySide.LEFT,
        ),
    )
    ambiguous_hypothesis = _admit(ambiguous, [3])
    explicit_hypothesis = _admit(explicit, [3])

    ambiguous_invariants = InvariantMiner().mine(
        ambiguous, ambiguous_hypothesis, _typed(ambiguous_hypothesis)
    )
    explicit_invariants = InvariantMiner().mine(
        explicit, explicit_hypothesis, _typed(explicit_hypothesis)
    )

    assert not any(item.kind == "modular_constraint" for item in ambiguous_invariants)
    assert any(item.kind == "modular_constraint" for item in explicit_invariants)


def test_integrality_miner_rejects_fraction_nested_inside_sum() -> None:
    problem = ProblemAnalyzer().analyze(
        r"Find all integers n such that floor(n/2)+\frac{1}{2}=1."
    )
    hypothesis = _admit(problem, [1])
    invariants = InvariantMiner().mine(problem, hypothesis, _typed(hypothesis))

    assert not any(item.kind == "modular_constraint" for item in invariants)


def test_modular_contradiction_closes_an_explicit_empty_candidate() -> None:
    problem = ProblemAnalyzer().analyze(
        r"Find all integers n such that floor(n/2)=\frac{2*n+1}{2}."
    )
    hypothesis = _admit(problem, [])

    summary, result = ProofByAbsenceEngine().run(problem, hypothesis)

    assert summary.status is AbsenceClosureStatus.CLOSED_SYMBOLIC
    assert summary.completeness_verified is True
    assert summary.exact_closure is True
    assert result.output_data["certificate"]["exact_closure_certificate"][
        "candidate_values"
    ] == []


def test_unrelated_integer_word_does_not_shrink_real_search_domain() -> None:
    problem = ProblemAnalyzer().analyze(
        "Find all real x such that x^2=2, where m is an integer."
    )
    hypothesis = _admit(problem, [])
    invariants = InvariantMiner().mine(problem, hypothesis, _typed(hypothesis))

    assert not any(item.kind == "exact_constraint_solution" for item in invariants)


def test_raw_problem_expression_cannot_execute_python(tmp_path: Path) -> None:
    marker = tmp_path / "pbae-owned"
    problem = ProblemAnalyzer().analyze(
        "Find all integers n such that "
        f"__import__('pathlib').Path('{marker.as_posix()}').touch()=1."
    )
    hypothesis = _admit(problem, [1])
    invariants = InvariantMiner().mine(problem, hypothesis, _typed(hypothesis))

    assert marker.exists() is False
    assert not any(item.kind == "exact_constraint_solution" for item in invariants)


def test_one_broken_miner_operator_does_not_erase_other_invariants() -> None:
    class BrokenModularMiner(InvariantMiner):
        def _integrality_modular_invariants(self, problem):  # type: ignore[override]
            raise RuntimeError("synthetic operator failure")

    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    invariants, diagnostics = BrokenModularMiner().mine_with_diagnostics(
        problem, hypothesis, _typed(hypothesis)
    )

    assert any(item.kind == "candidate_complement" for item in invariants)
    modular = next(item for item in diagnostics if item.operator == "integrality_modular")
    assert modular.status is InvariantMiningStatus.ERROR
    assert "synthetic operator failure" in modular.reason


def test_debate_obligations_and_resolutions_are_mirrored_into_proof_dag() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)
    arena = AdversarialSelfDebate(attack_count=5)
    attack = arena.generate(problem, hypothesis, typed)[0]
    resolution = arena.resolve(
        attack,
        problem=problem,
        hypothesis=hypothesis,
        typed_candidate=typed,
        invariants=[],
        exact_closure=False,
    )
    graph = ConstraintPropagationGraph(problem, hypothesis)

    attack_node, resolution_node = graph.add_attack(attack, resolution)

    assert attack_node in graph.nodes
    assert resolution_node in graph.nodes
    assert graph.nodes[attack_node].certificate["logical_role"] == "challenge_not_derived_fact"
    assert graph.nodes[resolution_node].depends_on == [attack_node]
    assert len(graph.dag.edges) == 2
    assert all(node.terminal is False for node in graph.dag.nodes.values())


class _AttackProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.policies: list[Any] = []

    async def complete_text(self, prompt: str) -> str:
        raise AssertionError("text completion is not used")

    async def complete_json(self, prompt: str, schema):
        del prompt
        self.calls += 1
        self.policies.append(current_llm_request_policy())
        return schema.model_validate(
            ConciseDevilAdvocateAttackProposal(
                attack_vector=DevilAttackVector.ALTERNATIVE_STRUCTURE,
                attack_hypothesis="A second algebraic branch may exist.",
                refutation_obligation="Prove the branch partition exhaustive.",
            ).model_dump(mode="json")
        )


def test_llm_debate_uses_bounded_policy_and_keeps_llm_attacks() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    provider = _AttackProvider()
    arena = AdversarialSelfDebate(
        attack_count=5,
        llm_provider=provider,
        llm_enabled=True,
        llm_reasoning_effort="low",
        llm_max_tokens=1024,
    )

    attacks = arena.generate(problem, hypothesis, _typed(hypothesis))

    assert provider.calls == 1
    assert len(attacks) == 5
    assert {item.source for item in attacks} == {"heuristic", "llm"}
    assert provider.policies[0].label == "proof_by_absence_debate"
    assert provider.policies[0].reasoning_effort == "low"
    assert provider.policies[0].max_tokens == 1024
    assert provider.policies[0].timeout_seconds == 120.0


def test_task_kind_match_alone_does_not_refute_quantifier_attack() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)
    arena = AdversarialSelfDebate(attack_count=5)
    attack = next(
        item
        for item in arena.generate(problem, hypothesis, typed)
        if item.attack_vector is DevilAttackVector.QUANTIFIER_SCOPE
    )

    resolution = arena.resolve(
        attack,
        problem=problem,
        hypothesis=hypothesis,
        typed_candidate=typed,
        invariants=[],
        exact_closure=False,
    )

    assert resolution.status == "open"
    assert resolution.verified is False
    assert resolution.certificate["task_kind_match_is_not_quantifier_proof"] is True


def test_partial_pbae_result_does_not_increment_hypothesis_evidence() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that floor(n/2)=0.")
    hypothesis = _admit(problem, [0, 1])
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[hypothesis],
    )
    before = hypothesis.evidence_count
    summary = ProofByAbsenceEngine().run(problem, hypothesis)[0]
    assert summary.status in {AbsenceClosureStatus.PARTIAL, AbsenceClosureStatus.UNSUPPORTED}
    result = ProofByAbsenceEngine._experiment(summary)

    state.add_experiment_result(result)

    assert hypothesis.evidence_count == before
    assert result.output_data["claim_support"] is False


def test_pbae_skips_a_candidate_with_validated_counterexample() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    hypothesis.experiments.append(
        ExperimentResult(
            id="E-refuted",
            hypothesis_id=hypothesis.id,
            tool_name="candidate_falsification",
            status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
            verification_level=VerificationLevel.SAMPLED_TESTS,
            output_data={"candidate_counterexample_validated": True},
            counterexample={"n": 2},
        )
    )

    assert ProofByAbsenceEngine.should_run(problem, hypothesis) is False

class _FailingAttackProvider:
    def __init__(self) -> None:
        self.calls = 0

    async def complete_text(self, prompt: str) -> str:
        del prompt
        raise AssertionError("text completion is not used")

    async def complete_json(self, prompt: str, schema):
        del prompt, schema
        self.calls += 1
        raise RuntimeError("synthetic debate provider failure")


def test_llm_debate_failure_is_audited_and_heuristics_remain_available() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    provider = _FailingAttackProvider()
    arena = AdversarialSelfDebate(
        attack_count=5,
        llm_provider=provider,
        llm_enabled=True,
        llm_reasoning_effort="low",
        llm_max_tokens=512,
    )

    attacks = arena.generate(problem, hypothesis, _typed(hypothesis))

    assert provider.calls == 1
    assert len(attacks) == 5
    assert all(item.source == "heuristic" for item in attacks)
    assert arena.llm_attempts == 1
    assert arena.llm_provider_invocations == 1
    assert arena.llm_requests == 1
    assert arena.llm_successful_requests == 0
    assert arena.llm_failed_requests == 1
    assert arena.llm_error == "RuntimeError: synthetic debate provider failure"


def test_untrusted_or_claim_negative_exact_evidence_cannot_close_completeness() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that floor(n/2)=0.")
    hypothesis = _admit(problem, [0, 1])
    for index, (status, claim_support) in enumerate(
        [
            (ExperimentStatus.ERROR, True),
            (ExperimentStatus.SYMBOLIC_SUPPORT, False),
        ],
        start=1,
    ):
        hypothesis.experiments.append(
            ExperimentResult(
                id=f"E-untrusted-{index}",
                hypothesis_id=hypothesis.id,
                tool_name="synthetic_exact_claim",
                status=status,
                verification_level=VerificationLevel.SYMBOLIC,
                output_data={
                    "claim_support": claim_support,
                    "verified_obligations": [
                        "candidate_necessity",
                        "candidate_completeness",
                    ],
                    "obligation_levels": {
                        "candidate_necessity": 4,
                        "candidate_completeness": 4,
                    },
                    "universal_proof": True,
                },
                error="synthetic" if status is ExperimentStatus.ERROR else None,
            )
        )

    summary, _ = ProofByAbsenceEngine().run(problem, hypothesis)

    assert summary.completeness_verified is False
    assert summary.exact_closure is False


def test_exact_closure_does_not_spend_llm_debate_budget() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    hypothesis.experiments.append(
        ExperimentResult(
            id="E-positive-before-pbae",
            hypothesis_id=hypothesis.id,
            tool_name="candidate_check",
            status=ExperimentStatus.PASSED,
            verification_level=VerificationLevel.SAMPLED_TESTS,
            output_data={
                "verified_obligations": ["candidate_sufficiency"],
                "obligation_levels": {"candidate_sufficiency": 2},
            },
        )
    )
    provider = _FailingAttackProvider()

    summary, _ = ProofByAbsenceEngine(
        llm_provider=provider,
        llm_attacks_enabled=True,
    ).run(problem, hypothesis)

    assert summary.completeness_verified is True
    assert provider.calls == 0
    assert summary.llm_attack_attempts == 0
    assert summary.llm_attack_requests == 0


def test_unrelated_floor_cannot_certify_integrality_of_another_equality_side() -> None:
    problem = ProblemAnalyzer().analyze(
        r"Let k=floor(x). Find all integers n such that n/2=\frac{1}{2}."
    )
    hypothesis = _admit(problem, [1])

    invariants = InvariantMiner().mine(problem, hypothesis, _typed(hypothesis))

    assert not any(item.kind == "modular_constraint" for item in invariants)


def test_constraint_graph_rejects_unknown_dependency_instead_of_reparenting_silently() -> None:
    from math_research_agent.core.schemas import AbsenceInvariant

    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    graph = ConstraintPropagationGraph(problem, hypothesis)
    malformed = AbsenceInvariant(
        id="I-malformed-dependency",
        kind="synthetic",
        statement="A malformed future operator emitted a dangling dependency.",
        derivation="synthetic",
        dependencies=["C-does-not-exist"],
        verified=True,
        verification_level=VerificationLevel.SYMBOLIC,
    )

    try:
        graph.add_invariant(malformed)
    except RuntimeError as exc:
        assert "unknown constraint nodes" in str(exc)
    else:
        raise AssertionError("Dangling proof dependencies must fail closed.")


def test_engine_topologically_orders_invariant_dependencies() -> None:
    from math_research_agent.core.schemas import AbsenceInvariant

    class ReversedDependencyMiner(InvariantMiner):
        def mine_with_diagnostics(self, problem, hypothesis, typed_candidate):
            del problem, hypothesis, typed_candidate
            parent = AbsenceInvariant(
                id="I-parent",
                kind="synthetic",
                statement="Parent invariant.",
                derivation="synthetic_parent",
                verified=True,
                verification_level=VerificationLevel.SYMBOLIC,
            )
            child = AbsenceInvariant(
                id="I-child",
                kind="synthetic",
                statement="Child invariant.",
                derivation="synthetic_child",
                dependencies=["I-parent"],
                verified=True,
                verification_level=VerificationLevel.SYMBOLIC,
            )
            return [child, parent], []

    problem = ProblemAnalyzer().analyze("Find all integers n such that floor(n/2)=0.")
    hypothesis = _admit(problem, [0, 1])

    summary, _ = ProofByAbsenceEngine(
        invariant_miner=ReversedDependencyMiner()
    ).run(problem, hypothesis)

    assert summary.status is AbsenceClosureStatus.PARTIAL
    nodes = {node.derivation: node for node in summary.constraint_nodes}
    assert nodes["synthetic_child"].depends_on == [nodes["synthetic_parent"].id]


def test_engine_rejects_cyclic_invariant_dependencies() -> None:
    from math_research_agent.core.schemas import AbsenceInvariant

    class CyclicDependencyMiner(InvariantMiner):
        def mine_with_diagnostics(self, problem, hypothesis, typed_candidate):
            del problem, hypothesis, typed_candidate
            return [
                AbsenceInvariant(
                    id="I-a",
                    kind="synthetic",
                    statement="A.",
                    derivation="a",
                    dependencies=["I-b"],
                    verified=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                ),
                AbsenceInvariant(
                    id="I-b",
                    kind="synthetic",
                    statement="B.",
                    derivation="b",
                    dependencies=["I-a"],
                    verified=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                ),
            ], []

    problem = ProblemAnalyzer().analyze("Find all integers n such that floor(n/2)=0.")
    hypothesis = _admit(problem, [0, 1])

    summary, result = ProofByAbsenceEngine(
        invariant_miner=CyclicDependencyMiner()
    ).run(problem, hypothesis)

    assert summary.status is AbsenceClosureStatus.ERROR
    assert result.status is ExperimentStatus.ERROR
    assert "cycle or dangling reference" in summary.reason
