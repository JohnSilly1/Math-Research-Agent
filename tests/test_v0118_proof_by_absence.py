from __future__ import annotations

import json
from pathlib import Path

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.profiles import apply_architecture_profile
from math_research_agent.core.schemas import (
    AbsenceClosureStatus,
    ExperimentResult,
    ExperimentStatus,
    LinearFunctionConvention,
    SemanticConventions,
    VerificationLevel,
)
from math_research_agent.llm.schemas import (
    FunctionFamilyProposal,
    FunctionFamilySetCandidateProposal,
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


def _shell(problem, claim: str):
    assert problem.research_contract is not None
    return HypothesisProposal(
        claim=claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="deterministic absence search",
        tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
    )


def _admit(problem, candidate, claim: str):
    return HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[_shell(problem, claim)]),
        first_id=1,
        source="pbae_test",
        require_minimum=1,
        context=None,
        structured_candidates=[candidate],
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


def test_constraint_graph_is_backed_by_proof_dag_and_cycle_is_not_closure() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[-1, 1]),
        "The complete set is {-1,1}.",
    )
    graph = ConstraintPropagationGraph(problem, hypothesis)
    invariant = InvariantMiner()._candidate_complement_invariant(
        problem, hypothesis, _typed(hypothesis)
    )
    node_id = graph.add_invariant(invariant)

    assert node_id in graph.nodes
    assert len(graph.dag.nodes) == 2
    assert len(graph.dag.edges) == 1
    assert graph.dag.nodes[graph.dag.root_id].terminal is False
    # An implication graph existing (or even containing a cycle in its record layer) is not an
    # empty-complement certificate. Only explicit ``close`` creates a proved terminal state.
    graph.nodes[node_id].implies.append("C0")
    assert all(not node.terminal for node in graph.dag.nodes.values())


def test_five_devil_attacks_are_audit_obligations_not_completeness_votes() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[-1, 1]),
        "The complete set is {-1,1}.",
    )
    typed = _typed(hypothesis)
    debate = AdversarialSelfDebate(attack_count=5)
    attacks = debate.generate(problem, hypothesis, typed)
    resolutions = [
        debate.resolve(
            attack,
            problem=problem,
            hypothesis=hypothesis,
            typed_candidate=typed,
            invariants=[],
            exact_closure=False,
        )
        for attack in attacks
    ]

    assert len(attacks) == 5
    assert any(item.status == "open" for item in resolutions)
    assert all(attack.exhaustive_partition is False for attack in attacks)


def test_floor_sum_miner_finds_exact_integrality_residue_invariant() -> None:
    case = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[0])
    problem = ProblemAnalyzer().analyze(
        case["problem_text"],
        semantic_conventions=SemanticConventions.model_validate(
            case.get("semantic_conventions", {})
        ),
    )
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[3]),
        "The complete set is {3}.",
    )
    invariants = InvariantMiner().mine(problem, hypothesis, _typed(hypothesis))
    modular = [item for item in invariants if item.kind == "modular_constraint"]

    assert modular
    assert any(item.certificate["modulus"] == 4 for item in modular)
    assert any(item.certificate["allowed_residues"] == [3] for item in modular)
    assert all(item.verified for item in modular)


def test_permutation_miner_finds_generic_bijection_and_floor_invariants() -> None:
    case = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[1])
    problem = ProblemAnalyzer().analyze(case["problem_text"])
    hypothesis = _admit(
        problem,
        # Formula proposals are imported indirectly through the broad tagged union in engine;
        # use the deterministic fallback agent in the end-to-end test below for the full formula.
        IntegerSetCandidateProposal(integer_values=[1]),
        "A placeholder candidate for invariant mining.",
    ) if False else None
    # The permutation invariants depend only on the immutable problem source and are generic
    # theorem schemas for finite bijections and floors.
    invariants = InvariantMiner()._permutation_invariants(problem)

    methods = {item.certificate["method"] for item in invariants}
    assert "finite_bijection_product_cancellation" in methods
    assert "integer_layer_cake_identity" in methods


def test_functional_equation_miner_uses_exact_substitution_without_regularity() -> None:
    case = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[2])
    problem = ProblemAnalyzer().analyze(
        case["problem_text"],
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    hypothesis = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"]),
                FunctionFamilyProposal(expression="-2*x**3+c", parameters=["c"]),
            ]
        ),
        "The complete non-linear families are ±2*x^3+c.",
    )
    invariants = InvariantMiner().mine(problem, hypothesis, _typed(hypothesis))

    substitutions = [item for item in invariants if item.kind == "symmetric_substitution"]
    degrees = [item for item in invariants if item.kind == "degree_analysis"]
    assert substitutions
    assert len(degrees) == 2
    assert all(item.certificate.get("regularity_assumptions_used", []) == [] for item in substitutions)
    assert all(item.certificate["residual"] == "0" for item in degrees)
    assert all(item.certificate["does_not_prove_completeness"] is True for item in degrees)


def test_exact_algebraic_closure_is_found_without_prior_completeness_evidence() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[-1, 1]),
        "The complete set is {-1,1}.",
    )
    hypothesis.experiments.append(
        ExperimentResult(
            id="E-satisfaction",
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

    summary, result = ProofByAbsenceEngine().run(problem, hypothesis)

    assert summary.status is AbsenceClosureStatus.CLOSED_SYMBOLIC
    assert summary.completeness_verified is True
    assert summary.exact_closure is True
    assert result.output_data["verified_obligations"] == [
        "candidate_completeness",
        "candidate_necessity",
    ]


def test_existing_symbolic_label_without_universal_scope_cannot_fake_closure() -> None:
    problem = ProblemAnalyzer().analyze(
        "Find all integers n such that floor(n/2)=0."
    )
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[0, 1]),
        "The complete set is {0,1}.",
    )
    hypothesis.experiments.append(
        ExperimentResult(
            id="E-partial",
            hypothesis_id=hypothesis.id,
            tool_name="symbolic_check",
            status=ExperimentStatus.SYMBOLIC_SUPPORT,
            verification_level=VerificationLevel.SYMBOLIC,
            output_data={
                "verified_obligations": ["candidate_necessity", "candidate_completeness"],
                "obligation_levels": {
                    "candidate_necessity": 4,
                    "candidate_completeness": 4,
                },
                "universal_proof": False,
            },
        )
    )
    summary, _ = ProofByAbsenceEngine().run(problem, hypothesis)
    assert summary.completeness_verified is False


def test_imo_pilot_three_runs_pbae_without_false_completeness_or_llm_calls(tmp_path: Path) -> None:
    cases = [json.loads(line) for line in PILOT_PATH.read_text(encoding="utf-8").splitlines()]
    observed_kinds: set[str] = set()
    for case in cases:
        config = apply_architecture_profile(
            AgentConfig(),
            "research",
            state_dir=tmp_path / case["id"],
        ).model_copy(
            update={
                "llm_enabled": False,
                "audit_enabled": False,
                "strategy_memory_enabled": False,
                "negative_knowledge_enabled": False,
                "personal_mathlib_enabled": False,
                "proof_search_enabled": False,
            }
        )
        report = MathResearchAgent(config=config).run(
            case["problem_text"],
            semantic_conventions=SemanticConventions.model_validate(
                case.get("semantic_conventions", {})
            ),
        )

        assert report.run_metrics.llm_api_requests == 0
        assert report.run_metrics.proof_by_absence_runs == 1
        summary = report.proof_by_absence_summaries[0]
        assert summary.status is AbsenceClosureStatus.PARTIAL
        assert summary.completeness_verified is False
        assert summary.proof_dag_node_count >= 2
        assert len(summary.attacks) == 5
        assert report.answer_completeness_confidence < 0.9
        observed_kinds.update(item.kind for item in summary.invariants)

    assert "modular_constraint" in observed_kinds
    assert "structural_invariant" in observed_kinds
    assert "symmetric_substitution" in observed_kinds


def test_exact_closure_terminal_depends_only_on_verified_proof_and_audit_nodes() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[-1, 1]),
        "The complete set is {-1,1}.",
    )
    hypothesis.experiments.append(
        ExperimentResult(
            id="E-satisfaction-for-dag",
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

    summary, _ = ProofByAbsenceEngine().run(problem, hypothesis)

    closure = next(
        node
        for node in summary.constraint_nodes
        if node.derivation == "exact_constraint_closure"
    )
    nodes = {node.id: node for node in summary.constraint_nodes}
    assert closure.verified is True
    assert closure.depends_on
    assert all(nodes[node_id].verified for node_id in closure.depends_on)
    assert any(
        nodes[node_id].derivation == "solve_conservative_univariate_polynomial_relation"
        for node_id in closure.depends_on
    )
    assert sum(
        nodes[node_id].derivation == "adversarial_resolution"
        for node_id in closure.depends_on
    ) == len(summary.attacks)
