from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from math_research_agent.benchmark.completeness_slice import (
    AuthoritativeCompletenessRecord,
    problem_digest,
    validate_heldout_completeness_slice,
)
from math_research_agent.benchmark.schemas import BenchmarkCase
from math_research_agent.core.schemas import (
    AbsenceClosureStatus,
    ClosureBackendStatus,
    VerificationLevel,
)
from math_research_agent.llm.schemas import (
    HypothesisProposal,
    HypothesisProposalBatch,
    IntegerSetCandidateProposal,
)
from math_research_agent.proof_search.absence import InvariantMiner, ProofByAbsenceEngine
from math_research_agent.proof_search.closure_backends import (
    AlgebraicConstraintIRBuilder,
    ClosureBackendOrchestrator,
    GroebnerComplementBackend,
    Z3SMTComplementBackend,
    _parse_polynomial_ast,
)
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata


PILOT_PATH = Path(__file__).parents[1] / "benchmarks" / "imo_canary_3.jsonl"


class _NoExactUnivariateMiner(InvariantMiner):
    def _algebraic_solution_invariants(self, problem, typed_candidate):  # type: ignore[override]
        return []


def _admit(problem, values: list[int], claim: str = "complete candidate"):
    assert problem.research_contract is not None
    shell = HypothesisProposal(
        claim=claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="exact industrial closure",
        tests_to_run=["candidate_symbolic_check"],
    )
    return HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[shell]),
        first_id=1,
        source="v0120_test",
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


def test_safe_polynomial_ast_rejects_code_execution(tmp_path: Path) -> None:
    marker = tmp_path / "must_not_exist"
    payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('owned')"
    with pytest.raises(Exception):
        _parse_polynomial_ast(
            payload,
            variable_name="n",
            max_degree=16,
            max_terms=256,
            max_chars=2_000,
        )
    assert not marker.exists()


def test_constraint_ir_translates_only_explicit_source_relation() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))

    assert ir is not None
    assert reason == "conservative_source_relation_translation"
    assert ir.domain == "integer"
    assert len(ir.relations) == 1
    assert ir.relations[0].operator == "eq"
    assert str(ir.relations[0].residual) in {"n**2 - 1", "-1 + n**2"}



def test_solver_domain_is_not_taken_from_analyzer_assumptions() -> None:
    problem = ProblemAnalyzer().analyze("Find all n such that n^2=1.")
    # The analyzer may populate generic real-variable assumptions, but the immutable source did
    # not specify the quantified numeric domain. Exact solver closure must therefore abstain.
    hypothesis = _admit(problem, [-1, 1])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))
    assert ir is None
    assert reason == "numeric_domain_not_explicitly_certified"


@pytest.mark.parametrize(
    ("problem_text", "expected_domain"),
    [
        (r"Find all n ∈ \mathbb{Z} such that n^2=1.", "integer"),
        (r"Find all x ∈ \mathbb{R} such that x^2=1.", "real"),
        ("Find all n in Z such that n^2=1.", "integer"),
    ],
)
def test_solver_supports_source_bound_membership_domains(
    problem_text: str, expected_domain: str
) -> None:
    problem = ProblemAnalyzer().analyze(problem_text)
    hypothesis = _admit(problem, [-1, 1])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))
    assert ir is not None, reason
    assert ir.domain == expected_domain


def test_solver_domain_is_bound_to_search_variable_not_stray_domain_word() -> None:
    problem = ProblemAnalyzer().analyze(
        "Find all real x such that x^2=1; an auxiliary integer k may be introduced in a proof."
    )
    hypothesis = _admit(problem, [-1, 1])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))
    assert ir is not None, reason
    assert ir.domain == "real"


def test_solver_domain_conflict_fails_closed() -> None:
    problem = ProblemAnalyzer().analyze(
        "Find all real x such that x^2=1 and x in Z."
    )
    hypothesis = _admit(problem, [-1, 1])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))
    assert ir is None
    assert reason == "numeric_domain_not_explicitly_certified"

def test_constraint_ir_rejects_source_disjunction_instead_of_guessing() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=1 or n=2.")
    hypothesis = _admit(problem, [1, 2])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))

    assert ir is not None
    assert ir.relations == ()
    assert "source_disjunction_requires_explicit_branch_ir" in reason


def test_constraint_ir_rejects_variable_denominator() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that 1/n=1.")
    hypothesis = _admit(problem, [1])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))

    assert ir is not None
    assert ir.relations == ()
    assert "relation_is_not_a_supported_polynomial_atom" in reason


def test_constraint_ir_does_not_translate_floor_problem_as_polynomial() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that floor(n/2)=0.")
    hypothesis = _admit(problem, [0, 1])
    ir, reason = AlgebraicConstraintIRBuilder().build(problem, _typed(hypothesis))

    assert ir is not None
    assert ir.relations == ()
    assert "non_polynomial_construct" in reason


def test_groebner_proves_exact_candidate_complement_empty() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)

    result = GroebnerComplementBackend(timeout_seconds=5.0).run(ir, typed)

    assert result.status is ClosureBackendStatus.CLOSED
    assert result.exact is True
    assert result.verification_level is VerificationLevel.SYMBOLIC
    assert result.certificate["complement_empty"] is True
    assert result.certificate["unit_ideal"] is True
    assert result.certificate["sat_result_is_never_proof"] is True


def test_groebner_does_not_close_incomplete_candidate() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [1])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)

    result = GroebnerComplementBackend(timeout_seconds=5.0).run(ir, typed)

    assert result.status is ClosureBackendStatus.NOT_CLOSED
    assert result.exact is False
    assert result.certificate["complement_empty"] is False



@pytest.mark.parametrize(
    ("relation", "candidate"),
    [
        ("(n-2)*(n+3)=0", [-3, 2]),
        ("(n-1)*(n+1)*(n-4)=0", [-1, 1, 4]),
        ("(n+5)^2*(n-7)=0", [-5, 7]),
        ("3*(n-2)*(n+2)=0", [-2, 2]),
    ],
)
def test_groebner_known_factor_families_close_without_case_rules(
    relation: str, candidate: list[int]
) -> None:
    problem = ProblemAnalyzer().analyze(f"Find all integers n such that {relation}.")
    hypothesis = _admit(problem, candidate)
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)
    result = GroebnerComplementBackend(timeout_seconds=5.0).run(ir, typed)
    assert result.status is ClosureBackendStatus.CLOSED
    assert result.certificate["unit_ideal"] is True


@pytest.mark.parametrize(
    ("relation", "candidate"),
    [
        ("(n-2)*(n+3)=0", [2]),
        ("(n-1)*(n+1)*(n-4)=0", [-1, 1]),
    ],
)
def test_groebner_known_factor_families_do_not_close_incomplete_sets(
    relation: str, candidate: list[int]
) -> None:
    problem = ProblemAnalyzer().analyze(f"Find all integers n such that {relation}.")
    hypothesis = _admit(problem, candidate)
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)
    result = GroebnerComplementBackend(timeout_seconds=5.0).run(ir, typed)
    assert result.status is ClosureBackendStatus.NOT_CLOSED
    assert result.exact is False

def test_groebner_complex_superset_is_conservative_for_real_domain() -> None:
    # x^2+1=0 has no real solutions but does have complex solutions. Groebner over the algebraic
    # closure therefore must NOT claim real-domain closure. SMT may close this when available.
    problem = ProblemAnalyzer().analyze("Find all real x such that x^2+1=0.")
    hypothesis = _admit(problem, [])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)

    result = GroebnerComplementBackend(timeout_seconds=5.0).run(ir, typed)

    assert result.status is ClosureBackendStatus.NOT_CLOSED
    assert result.certificate["complement_empty"] is False


def test_groebner_refuses_order_constraints() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2<=1.")
    hypothesis = _admit(problem, [-1, 0, 1])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)

    result = GroebnerComplementBackend(timeout_seconds=5.0).run(ir, typed)

    assert result.status is ClosureBackendStatus.UNSUPPORTED
    assert "delegated to SMT" in result.reason


def test_smt_missing_dependency_is_explicitly_unavailable() -> None:
    if Z3SMTComplementBackend.available():
        pytest.skip("z3 is installed in this environment; the unavailable-path test is inapplicable")
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2<=1.")
    hypothesis = _admit(problem, [-1, 0, 1])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)

    result = Z3SMTComplementBackend(timeout_seconds=1.0).run(ir, typed, [])

    assert result.status is ClosureBackendStatus.UNAVAILABLE
    assert result.exact is False
    assert result.certificate["optional_dependency"].startswith("z3-solver")



def test_groebner_refuses_oversized_candidate_complement() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, list(range(100)))
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)

    result = GroebnerComplementBackend(
        timeout_seconds=1.0,
        max_candidate_values=64,
    ).run(ir, typed)

    assert result.status is ClosureBackendStatus.UNSUPPORTED
    assert "more than 64 values" in result.reason


def test_z3_runtime_path_when_dependency_is_available() -> None:
    # This test is intentionally non-skipping: in the base environment it validates the explicit
    # UNAVAILABLE path; in an SMT-enabled environment it validates real integer branch closure.
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2<=1.")
    hypothesis = _admit(problem, [-1, 0, 1])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)
    backend = Z3SMTComplementBackend(timeout_seconds=2.0)
    result = backend.run(ir, typed, [])

    if backend.available():
        assert result.status is ClosureBackendStatus.CLOSED
        assert result.exact is True
        assert result.certificate["complement_empty"] is True
    else:
        assert result.status is ClosureBackendStatus.UNAVAILABLE
        assert result.exact is False

def test_closure_backends_share_one_hard_budget() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)

    diagnostics = ClosureBackendOrchestrator(
        groebner_enabled=True,
        smt_enabled=True,
        solver_timeout_seconds=0.02,
    ).run(problem, typed, [], budget_seconds=0.02)

    assert diagnostics[0].status is ClosureBackendStatus.TIMEOUT
    assert diagnostics[-1].status is ClosureBackendStatus.TIMEOUT
    assert diagnostics[-1].certificate.get("not_invoked") is True


def test_orchestrator_never_needs_smt_after_exact_groebner_closure() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)

    diagnostics = ClosureBackendOrchestrator(
        groebner_enabled=True,
        smt_enabled=True,
        solver_timeout_seconds=5.0,
    ).run(problem, typed, [])

    assert len(diagnostics) == 1
    assert diagnostics[0].backend == "sympy_groebner_complement"
    assert diagnostics[0].status is ClosureBackendStatus.CLOSED


def test_pbae_uses_industrial_backend_certificate_in_proof_dag() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])

    summary, result = ProofByAbsenceEngine(
        invariant_miner=_NoExactUnivariateMiner(),
        llm_attacks_enabled=False,
        solver_timeout_seconds=5.0,
    ).run(problem, hypothesis)

    assert summary.status is AbsenceClosureStatus.CLOSED_SYMBOLIC
    assert summary.completeness_verified is True
    assert summary.certificate["engine"] == "proof_by_absence_v2"
    assert any(
        item.status is ClosureBackendStatus.CLOSED
        for item in summary.closure_backend_diagnostics
    )
    assert any(item.kind == "exact_complement_closure" for item in summary.invariants)
    assert result.output_data["proof_by_absence_status"] == "closed_symbolic"


def test_pbae_skips_industrial_backend_when_verified_invariant_already_closes() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])

    summary, _ = ProofByAbsenceEngine(
        llm_attacks_enabled=False,
        solver_timeout_seconds=5.0,
    ).run(problem, hypothesis)

    assert summary.completeness_verified is True
    assert summary.closure_backend_diagnostics == []
    assert summary.certificate["exact_closure_certificate"]["method"] == (
        "exact_invariant_solution_set_matches_candidate"
    )


def test_pbae_does_not_close_wrong_candidate_even_with_solver_backend() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [1])

    summary, _ = ProofByAbsenceEngine(
        llm_attacks_enabled=False,
        solver_timeout_seconds=5.0,
    ).run(problem, hypothesis)

    assert summary.completeness_verified is False
    assert summary.exact_closure is False


def test_solver_timeout_is_bounded_by_enclosing_pbae_timeout() -> None:
    engine = ProofByAbsenceEngine(
        timeout_seconds=0.75,
        solver_timeout_seconds=30.0,
    )
    assert engine.closure_backends.groebner.timeout_seconds == pytest.approx(0.75)
    assert engine.closure_backends.smt.timeout_seconds == pytest.approx(0.75)


def test_imo_floor_sum_is_not_falsely_closed_by_polynomial_backend() -> None:
    case = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[0])
    problem = ProblemAnalyzer().analyze(case["problem_text"])
    hypothesis = _admit(problem, [3])
    typed = _typed(hypothesis)

    diagnostics = ClosureBackendOrchestrator(
        solver_timeout_seconds=2.0,
    ).run(problem, typed, [])

    assert not any(item.status is ClosureBackendStatus.CLOSED for item in diagnostics)


def _external_case(
    *,
    case_id: str,
    problem_text: str,
    source: str = "miniF2F",
    split: str = "heldout",
    training_eligible: bool = False,
) -> BenchmarkCase:
    return BenchmarkCase(
        id=case_id,
        source=source,
        split=split,
        problem_text=problem_text,
        tags=["completeness", "find_all"],
        metadata={
            "training_eligible": training_eligible,
            "upstream_id": case_id,
            "source_problem_sha256": problem_digest(problem_text),
        },
    )


def test_heldout_slice_validator_requires_authoritative_provenance_for_trust() -> None:
    case = _external_case(case_id="mini-test-1", problem_text="Find all integers n such that n^2=4.")
    manifest_only = validate_heldout_completeness_slice(
        [case], minimum_cases=1, require_authoritative_provenance=False
    )
    assert manifest_only.manifest_valid is True
    assert manifest_only.valid is True

    without_index = validate_heldout_completeness_slice([case], minimum_cases=1)
    assert without_index.manifest_valid is True
    assert without_index.provenance_verified is False
    assert without_index.trust_ready is False
    assert without_index.valid is False

    authoritative = AuthoritativeCompletenessRecord(
        source=case.source,
        upstream_id=str(case.metadata["upstream_id"]),
        split=case.split,
        source_problem_sha256=problem_digest(case.problem_text),
    )
    verified = validate_heldout_completeness_slice(
        [case], authoritative_index=[authoritative], minimum_cases=1
    )
    assert verified.provenance_verified is True
    assert verified.trust_ready is True
    assert verified.valid is True


def test_heldout_slice_validator_rejects_training_leakage() -> None:
    case = _external_case(
        case_id="mini-train-1",
        problem_text="Find all integers n such that n^2=4.",
        split="train",
        training_eligible=True,
    )
    result = validate_heldout_completeness_slice([case], minimum_cases=1)
    assert result.valid is False
    assert any("split" in error for error in result.errors)
    assert any("training_eligible" in error for error in result.errors)


def test_heldout_slice_validator_rejects_development_canary_overlap() -> None:
    canary_text = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[0])["problem_text"]
    case = _external_case(case_id="copied-canary", problem_text=canary_text)
    result = validate_heldout_completeness_slice(
        [case],
        known_problem_texts=[canary_text],
        minimum_cases=1,
    )
    assert result.valid is False
    assert result.overlap_problem_digests == [problem_digest(canary_text)]



def test_heldout_slice_validator_rejects_near_duplicate_canary_formatting() -> None:
    canary_text = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[0])["problem_text"]
    reformatted = canary_text.replace("\\left", "").replace("\\right", "")
    reformatted = "  ".join(reformatted.split())
    case = _external_case(case_id="reformatted-canary", problem_text=reformatted)
    result = validate_heldout_completeness_slice(
        [case],
        known_problem_texts=[canary_text],
        minimum_cases=1,
    )
    assert result.valid is False
    assert result.overlap_problem_digests or result.near_overlap_case_ids

def test_heldout_slice_validator_rejects_forged_provenance_hash() -> None:
    case = _external_case(case_id="mini-test-2", problem_text="Find all integers n such that n^2=9.")
    case.metadata["source_problem_sha256"] = hashlib.sha256(b"different").hexdigest()
    result = validate_heldout_completeness_slice([case], minimum_cases=1)
    assert result.valid is False
    assert any("source_problem_sha256" in error for error in result.errors)
