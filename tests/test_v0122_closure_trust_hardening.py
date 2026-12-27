from __future__ import annotations

import hashlib

import pytest

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    MathDomain,
    SemanticConventions,
    VerificationLevel,
)
from math_research_agent.llm.schemas import (
    HypothesisProposal,
    HypothesisProposalBatch,
    IntegerSetCandidateProposal,
)
from math_research_agent.math_tools.synthesis_tool import _symbolic_univariate_polynomial_candidate
from math_research_agent.math_tools.verifier import Verifier
from math_research_agent.proof_search.absence import ProofByAbsenceEngine
from math_research_agent.proof_search.closure_backends import (
    AlgebraicConstraintIRBuilder,
    ClosureBackendError,
    ClosureBackendOrchestrator,
    _parse_polynomial_ast,
    problem_binding_digest,
)
from math_research_agent.research.candidate_contradictions import CandidateContradictionPropagator
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata


def _admit(problem, values: list[int], claim: str = "complete candidate"):
    assert problem.research_contract is not None
    shell = HypothesisProposal(
        claim=claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="v0.12.2 trust-boundary regression",
        tests_to_run=["candidate_symbolic_check"],
    )
    return HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[shell]),
        first_id=1,
        source="v0122_test",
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


def test_positive_integer_domain_is_preserved_in_source_ir() -> None:
    problem = ProblemAnalyzer().analyze(
        "Find all positive integers n such that n^2=1 and n^3=n."
    )
    ir, reason = AlgebraicConstraintIRBuilder().build_source(problem)
    assert ir is not None, reason
    assert ir.domain == "integer"
    assert ir.source_constraint_complete is True
    assert any(
        relation.operator == "gt" and str(relation.residual) == "n"
        for relation in ir.relations
    )


def test_positive_integer_e2e_never_admits_negative_root_as_solution() -> None:
    agent = MathResearchAgent(
        AgentConfig(
            llm_enabled=False,
            verification_cascade_enabled=True,
            proof_by_absence_enabled=True,
            proof_by_absence_llm_attacks_enabled=False,
            proof_by_absence_smt_enabled=False,
            proof_by_absence_solver_timeout_seconds=2.0,
            max_run_seconds=20.0,
        )
    )
    report = agent.run(
        "Find all positive integers n such that n^2=1 and n^3=n."
    )
    viable = [hypothesis for hypothesis in report.hypotheses if hypothesis.status.value != "refuted"]
    assert viable
    assert all(-1 not in _typed(hypothesis).integer_values for hypothesis in viable)
    assert any(_typed(hypothesis).integer_values == [1] for hypothesis in viable)
    # With SMT disabled, Groebner cannot use the positive-order atom to certify the complement.
    # Soundness requires an open/partial completeness obligation rather than a false CLOSED result.
    assert all(summary.completeness_verified is False for summary in report.proof_by_absence_summaries)


@pytest.mark.parametrize(
    "text",
    [
        "Find all integers n such that n^2=1 and n^3=n. Also require n>0.",
        "Find all integers n such that n^2=1 and n^3=n. Assume n is positive.",
    ],
)
def test_trailing_source_conditions_block_positive_sufficiency_claim(text: str) -> None:
    problem = ProblemAnalyzer().analyze(text)
    ir, reason = AlgebraicConstraintIRBuilder().build_source(problem)
    assert ir is not None, reason
    assert ir.source_constraint_complete is False

    hypothesis = _admit(problem, [-1, 1])
    result = _symbolic_univariate_polynomial_candidate(hypothesis)
    assert result.status is ExperimentStatus.UNSUPPORTED
    assert result.verification_level is VerificationLevel.UNCHECKED
    assert "complete translation" in result.notes or "complete" in result.notes.lower()


def test_error_experiment_cannot_launder_symbolic_obligation() -> None:
    hypothesis = Hypothesis(
        id="H1",
        claim="candidate",
        proof_obligations=["candidate_sufficiency"],
        domain=MathDomain.ALGEBRA,
        experiments=[
            ExperimentResult(
                id="E-forged-error",
                hypothesis_id="H1",
                tool_name="fault_injection",
                status=ExperimentStatus.ERROR,
                verification_level=VerificationLevel.UNCHECKED,
                output_data={
                    "verified_obligations": ["candidate_sufficiency"],
                    "obligation_levels": {
                        "candidate_sufficiency": int(VerificationLevel.SYMBOLIC)
                    },
                },
                error="synthetic failure",
            )
        ],
    )
    result = Verifier().verify(hypothesis)
    assert result.supports_claim is False
    assert result.level is VerificationLevel.UNCHECKED


def test_sampled_experiment_cannot_claim_formal_obligation_level() -> None:
    hypothesis = Hypothesis(
        id="H1",
        claim="candidate",
        proof_obligations=["candidate_sufficiency"],
        domain=MathDomain.ALGEBRA,
        experiments=[
            ExperimentResult(
                id="E-forged-level",
                hypothesis_id="H1",
                tool_name="fault_injection",
                status=ExperimentStatus.PASSED,
                verification_level=VerificationLevel.SAMPLED_TESTS,
                output_data={
                    "verified_obligations": ["candidate_sufficiency"],
                    "obligation_levels": {
                        "candidate_sufficiency": int(VerificationLevel.FORMAL)
                    },
                },
            )
        ],
    )
    result = Verifier().verify(hypothesis)
    assert result.supports_claim is False
    assert result.level is VerificationLevel.UNCHECKED


def test_nested_witness_cannot_exceed_parent_experiment_authority() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [1])
    parent = ExperimentResult(
        id="E-sampled-witness",
        hypothesis_id=hypothesis.id,
        tool_name="fault_injection",
        status=ExperimentStatus.PASSED,
        verification_level=VerificationLevel.SAMPLED_TESTS,
        output_data={
            "solution_witnesses_validated": True,
            "validated_solution_witnesses": [
                {
                    "kind": "integer_solution",
                    "verification_level": int(VerificationLevel.FORMAL),
                    "payload": {"value": 1},
                }
            ],
        },
    )
    witnesses = CandidateContradictionPropagator._validated_explicit_witnesses(
        hypothesis,
        _typed(hypothesis),
        parent,
        parent.output_data["validated_solution_witnesses"],
    )
    assert witnesses == []


def test_pbae_requires_trusted_candidate_evidence_before_absence_search() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    hypothesis.experiments.append(
        ExperimentResult(
            id="E-empty-positive-status",
            hypothesis_id=hypothesis.id,
            tool_name="fault_injection",
            status=ExperimentStatus.PASSED,
            verification_level=VerificationLevel.SAMPLED_TESTS,
            output_data={},
        )
    )
    assert ProofByAbsenceEngine.should_run(problem, hypothesis) is False


def test_solver_certificate_is_bound_to_semantic_problem_context() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1 and n^3=n.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)
    orchestrator = ClosureBackendOrchestrator(
        smt_enabled=False,
        solver_timeout_seconds=2.0,
    )
    diagnostics = orchestrator.run(problem, typed, [])
    assert diagnostics
    assert diagnostics[0].certificate.get("problem_binding_digest") == problem_binding_digest(problem)

    mutated = problem.model_copy(
        update={
            "semantic_conventions": SemanticConventions(
                linear_function="through_origin"
            )
        }
    )
    assert problem_binding_digest(mutated) != problem_binding_digest(problem)
    promoted = orchestrator.exact_closure(
        diagnostics,
        problem=mutated,
        typed_candidate=typed,
        invariants=[],
        target_obligations=["candidate_completeness"],
    )
    assert promoted is None


def test_polynomial_parser_rejects_computed_exponent_before_sympy_expansion() -> None:
    with pytest.raises(ClosureBackendError, match="exponent_must_be_literal_integer"):
        _parse_polynomial_ast(
            "n**(2**8)",
            variable_name="n",
            max_degree=16,
            max_terms=256,
            max_chars=2_000,
        )


def test_symbolic_checker_rejects_stale_problem_identity() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1 and n^3=n.")
    hypothesis = _admit(problem, [-1, 1])
    hypothesis.metadata["problem_identity"] = "0" * 64
    result = _symbolic_univariate_polynomial_candidate(hypothesis)
    assert result.status is ExperimentStatus.UNSUPPORTED
    assert "identity" in result.notes.lower()


def test_hypothesis_admission_preserves_authoritative_semantic_conventions() -> None:
    problem = ProblemAnalyzer().analyze(
        "Find all integers n such that n^2=1.",
        semantic_conventions=SemanticConventions(linear_function="through_origin"),
    )
    hypothesis = _admit(problem, [-1, 1])
    assert hypothesis.metadata["semantic_conventions"] == problem.semantic_conventions.model_dump(
        mode="json"
    )
