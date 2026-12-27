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
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    AbsenceInvariant,
    ClosureBackendStatus,
    VerificationLevel,
)
from math_research_agent.llm.schemas import (
    HypothesisProposal,
    HypothesisProposalBatch,
    IntegerSetCandidateProposal,
)
from math_research_agent.proof_search.absence import ProofByAbsenceEngine
from math_research_agent.proof_search.closure_backends import (
    AlgebraicConstraintIRBuilder,
    ClosureBackendOrchestrator,
    GroebnerComplementBackend,
    _verified_modular_constraint,
)
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata

ROOT = Path(__file__).parents[1]
CANARY_PATH = ROOT / "benchmarks" / "imo_canary_3.jsonl"
PILOT_PATH = ROOT / "benchmarks" / "imo_pilot_10.jsonl"


def _admit(problem, values: list[int], claim: str = "complete candidate"):
    assert problem.research_contract is not None
    shell = HypothesisProposal(
        claim=claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="exact closure hardening test",
        tests_to_run=["candidate_symbolic_check"],
    )
    return HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[shell]),
        first_id=1,
        source="v0121_test",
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


def _external_case(case_id: str, problem_text: str) -> BenchmarkCase:
    return BenchmarkCase(
        id=case_id,
        source="miniF2F",
        split="heldout",
        problem_text=problem_text,
        tags=["completeness", "find_all"],
        metadata={
            "training_eligible": False,
            "upstream_id": case_id,
            "source_problem_sha256": problem_digest(problem_text),
        },
    )


def _authority_for(case: BenchmarkCase) -> AuthoritativeCompletenessRecord:
    return AuthoritativeCompletenessRecord(
        source=case.source,
        upstream_id=str(case.metadata["upstream_id"]),
        split=case.split,
        source_problem_sha256=problem_digest(case.problem_text),
    )


def test_builtin_development_registry_blocks_exact_canary_overlap_without_caller_help() -> None:
    canary = json.loads(CANARY_PATH.read_text(encoding="utf-8-sig").splitlines()[0])
    case = _external_case("forged-external-copy", canary["problem_text"])
    result = validate_heldout_completeness_slice(
        [case],
        authoritative_index=[_authority_for(case)],
        minimum_cases=1,
    )
    assert result.valid is False
    assert result.manifest_valid is False
    assert result.overlap_problem_digests == [problem_digest(case.problem_text)]


def test_authority_index_disagreement_blocks_external_trust() -> None:
    case = _external_case("mini-authority-1", "Find all integers n such that n^2=25.")
    wrong = AuthoritativeCompletenessRecord(
        source=case.source,
        upstream_id=str(case.metadata["upstream_id"]),
        split=case.split,
        source_problem_sha256=hashlib.sha256(b"different upstream text").hexdigest(),
    )
    result = validate_heldout_completeness_slice(
        [case], authoritative_index=[wrong], minimum_cases=1
    )
    assert result.manifest_valid is True
    assert result.provenance_verified is False
    assert result.trust_ready is False
    assert case.id in result.unverified_provenance_case_ids


@pytest.mark.parametrize("index", [0, 1, 2])
def test_all_three_imo_canaries_are_outside_industrial_source_ir_scope(index: int) -> None:
    payload = json.loads(CANARY_PATH.read_text(encoding="utf-8-sig").splitlines()[index])
    problem = ProblemAnalyzer().analyze(payload["problem_text"])
    ir, reason = AlgebraicConstraintIRBuilder().build_source(problem)
    if index == 0:
        # FIND_ALL is a compatible task kind, but this canary still cannot become industrial
        # polynomial closure input: today its contract has no declared scalar search variable;
        # even if that metadata is improved later, floor/sum syntax is separately fail-closed.
        assert ir is None or ir.relations == ()
        assert reason in {
            "requires_exactly_one_declared_search_variable",
            "source_relation_skipped:non_polynomial_construct",
        }
    else:
        # optimize_min and functional_equation are intentionally outside this finite algebraic IR.
        assert ir is None
        assert reason == "task_kind_not_algebraic_classification"


def test_all_development_manifests_are_explicitly_nontraining() -> None:
    for path in (
        ROOT / "benchmarks" / "imo_canary_3.jsonl",
        ROOT / "benchmarks" / "imo_pilot_10.jsonl",
        ROOT / "benchmarks" / "imo_functional_linear_conventions_2.jsonl",
    ):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            assert payload["metadata"]["training_eligible"] is False
            assert payload["metadata"]["development_regression"] is True


def test_unverified_exact_invariant_cannot_close_pbae() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)
    digest = hashlib.sha256(problem.original_text.encode("utf-8")).hexdigest()
    invariant = AbsenceInvariant(
        id="I-forged-unverified",
        kind="exact_constraint_solution",
        statement="forged",
        derivation="test",
        verified=False,
        verification_level=VerificationLevel.SYMBOLIC,
        certificate={
            "method": "sympy_solveset_exact",
            "source_digest": digest,
            "domain_exhaustive": True,
            "exact_solution_set": [-1, 1],
        },
    )
    assert (
        ProofByAbsenceEngine._exact_closure_from_invariants(
            problem,
            [invariant],
            typed,
            ["candidate_completeness"],
        )
        is None
    )


def test_stale_source_exact_invariant_cannot_close_pbae_or_enter_solver_ir() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)
    stale = AbsenceInvariant(
        id="I-stale",
        kind="exact_constraint_solution",
        statement="stale relation",
        derivation="other problem",
        verified=True,
        verification_level=VerificationLevel.SYMBOLIC,
        certificate={
            "method": "sympy_solveset_exact",
            "source_digest": hashlib.sha256(b"another problem").hexdigest(),
            "variable": "n",
            "residual": "n - 99",
            "domain_exhaustive": True,
            "exact_solution_set": [-1, 1],
        },
    )
    assert (
        ProofByAbsenceEngine._exact_closure_from_invariants(
            problem, [stale], typed, ["candidate_completeness"]
        )
        is None
    )
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed, [stale])
    assert ir is not None
    assert all(str(item.residual) != "n - 99" for item in ir.relations)


def test_stale_modular_invariant_is_not_translated_to_smt_constraint() -> None:
    invariant = AbsenceInvariant(
        id="I-mod-stale",
        kind="modular_constraint",
        statement="n is even",
        derivation="other source",
        verified=True,
        verification_level=VerificationLevel.SYMBOLIC,
        certificate={
            "method": "complete_residue_exhaustion",
            "source_digest": "0" * 64,
            "variable": "n",
            "modulus": 2,
            "allowed_residues": [0],
        },
    )
    assert (
        _verified_modular_constraint(
            invariant,
            variable_name="n",
            expected_source_digest="1" * 64,
            expected_problem_binding_digest="2" * 64,
        )
        is None
    )


def test_bool_is_never_accepted_as_integer_modular_residue() -> None:
    invariant = AbsenceInvariant(
        id="I-mod-bool",
        kind="modular_constraint",
        statement="bad residue",
        derivation="test",
        verified=True,
        verification_level=VerificationLevel.SYMBOLIC,
        certificate={
            "method": "complete_residue_exhaustion",
            "source_digest": "1" * 64,
            "variable": "n",
            "modulus": 2,
            "allowed_residues": [False],
        },
    )
    assert (
        _verified_modular_constraint(
            invariant,
            variable_name="n",
            expected_source_digest="1" * 64,
            expected_problem_binding_digest="2" * 64,
        )
        is None
    )


def test_groebner_disagreement_with_independent_checker_fails_closed(monkeypatch) -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [1])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)

    def fake_worker(payload, *, timeout_seconds):
        del payload, timeout_seconds
        return (
            "ok",
            {
                "unit_ideal": True,
                "basis": ["1"],
                "basis_truncated": False,
                "basis_polynomial_count": 1,
                "basis_digest": "fake",
            },
            "ok",
        )

    monkeypatch.setattr(
        "math_research_agent.proof_search.closure_backends._run_groebner_isolated",
        fake_worker,
    )
    result = GroebnerComplementBackend(timeout_seconds=1.0).run(ir, typed)
    assert result.status is ClosureBackendStatus.ERROR
    assert result.exact is False
    assert result.certificate["cross_check_agreement"] is False


def test_stale_or_mutated_ir_certificate_is_rejected_at_promotion_boundary() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(problem, [-1, 1])
    typed = _typed(hypothesis)
    orchestrator = ClosureBackendOrchestrator(
        smt_enabled=False, solver_timeout_seconds=5.0
    )
    diagnostics = orchestrator.run(problem, typed, [])
    assert diagnostics[0].status is ClosureBackendStatus.CLOSED
    diagnostics[0].certificate["ir_digest"] = "0" * 64
    promoted = orchestrator.exact_closure(
        diagnostics,
        problem=problem,
        typed_candidate=typed,
        invariants=[],
        target_obligations=["candidate_completeness"],
    )
    assert promoted is None


def test_groebner_rejects_pathological_integer_literal_before_worker() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    huge = 10**101
    hypothesis = _admit(problem, [huge])
    typed = _typed(hypothesis)
    ir, _ = AlgebraicConstraintIRBuilder().build(problem, typed)
    result = GroebnerComplementBackend(timeout_seconds=1.0).run(ir, typed)
    assert result.status is ClosureBackendStatus.UNSUPPORTED
    assert "integer literal" in result.reason


def test_default_production_agent_gets_real_capability_delta_from_groebner() -> None:
    # The old exact-univariate miner only handles one equality.  This conjunction therefore
    # exercises the normal deterministic candidate path + symbolic sufficiency + PBAE backend,
    # without disabling any production component or injecting a test-only miner.
    problem_text = "Find all integers n such that n^2=1 and n^3=n."
    config = AgentConfig(
        llm_enabled=False,
        verification_cascade_enabled=True,
        proof_by_absence_enabled=True,
        proof_by_absence_llm_attacks_enabled=False,
        proof_by_absence_smt_enabled=False,
        proof_by_absence_solver_timeout_seconds=5.0,
        max_run_seconds=30.0,
    )
    agent = MathResearchAgent(config)
    report = agent.run(problem_text)
    state = agent.last_state
    assert state is not None
    assert report.hypotheses
    hypothesis = report.hypotheses[0]
    typed = _typed(hypothesis)
    assert sorted(typed.integer_values) == [-1, 1]
    symbolic = [
        item for item in report.experiments
        if item.hypothesis_id == hypothesis.id and item.tool_name == "candidate_symbolic_check"
    ]
    assert symbolic
    assert symbolic[0].verification_level is VerificationLevel.SYMBOLIC
    assert symbolic[0].output_data["candidate_discovery_is_evidence"] is False
    assert len(report.proof_by_absence_summaries) == 1
    summary = report.proof_by_absence_summaries[0]
    closed = [
        item for item in summary.closure_backend_diagnostics
        if item.status is ClosureBackendStatus.CLOSED
    ]
    assert len(closed) == 1
    assert closed[0].backend == "sympy_groebner_complement"
    assert closed[0].certificate["cross_check_agreement"] is True
    assert closed[0].certificate["complement_empty"] is True
    assert summary.completeness_verified is True
    assert summary.exact_closure is True
    assert summary.certificate["exact_closure_certificate"]["backend"] == (
        "sympy_groebner_complement"
    )


def test_conjunct_reordering_is_metamorphically_equivalent_for_closure() -> None:
    texts = [
        "Find all integers n such that n^2=1 and n^3=n.",
        "Find all integers n such that n^3=n and n^2=1.",
    ]
    certificates = []
    for text in texts:
        problem = ProblemAnalyzer().analyze(text)
        hypothesis = _admit(problem, [-1, 1])
        typed = _typed(hypothesis)
        diagnostics = ClosureBackendOrchestrator(
            smt_enabled=False, solver_timeout_seconds=5.0
        ).run(problem, typed, [])
        assert diagnostics[0].status is ClosureBackendStatus.CLOSED
        certificates.append(diagnostics[0].certificate)
    assert all(item["cross_check_agreement"] is True for item in certificates)
    assert all(item["complement_empty"] is True for item in certificates)


def test_learning_trace_loader_quarantines_nontraining_and_known_dev_problems(
    tmp_path: Path,
) -> None:
    from math_research_agent.benchmark.development_registry import (
        DEVELOPMENT_PROBLEM_RAW_SHA256,
    )
    from math_research_agent.learning.traces import load_proof_transitions

    dev_digest = next(iter(DEVELOPMENT_PROBLEM_RAW_SHA256))
    rows = [
        {
            "event_type": "proof_search_transition",
            "payload": {
                "episode_id": "dev-1",
                "index": 0,
                "state": "s",
                "action": "a",
                "legal_actions": ["a"],
                "next_state": "t",
                "reward": 1.0,
                "terminal": True,
                "verified": True,
                "outcome": "proved",
                "problem_digest": dev_digest,
                "training_eligible": True,
            },
        },
        {
            "event_type": "proof_search_transition",
            "payload": {
                "episode_id": "heldout-1",
                "index": 0,
                "state": "s",
                "action": "a",
                "legal_actions": ["a"],
                "next_state": "t",
                "reward": 1.0,
                "terminal": True,
                "verified": True,
                "outcome": "proved",
                "problem_digest": "f" * 64,
                "training_eligible": False,
            },
        },
        {
            "event_type": "proof_search_transition",
            "payload": {
                "episode_id": "train-1",
                "index": 0,
                "state": "s",
                "action": "a",
                "legal_actions": ["a"],
                "next_state": "t",
                "reward": 1.0,
                "terminal": True,
                "verified": True,
                "outcome": "proved",
                "problem_digest": "e" * 64,
                "training_eligible": True,
            },
        },
    ]
    path = tmp_path / "traces.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    normal = load_proof_transitions(path)
    assert [item.episode_id for item in normal] == ["train-1"]

    explicit_override = load_proof_transitions(path, allow_evaluation_data=True)
    assert {item.episode_id for item in explicit_override} == {
        "dev-1",
        "heldout-1",
        "train-1",
    }


def test_benchmark_runner_marks_evaluation_trace_provenance_in_agent_state() -> None:
    from math_research_agent.benchmark.runner import BenchmarkRunner

    agent = MathResearchAgent(
        AgentConfig(
            proof_search_enabled=True,
            proof_search_timeout_seconds=1.0,
            proof_search_iterations=8,
        )
    )
    case_payload = json.loads(CANARY_PATH.read_text(encoding="utf-8-sig").splitlines()[0])
    case = BenchmarkCase.model_validate(case_payload)
    BenchmarkRunner(lambda: agent, capture_agent_reports=False).run([case])

    assert agent.last_state is not None
    assert agent.last_state.run_metadata["benchmark_case_id"] == case.id
    assert agent.last_state.run_metadata["training_eligible"] is False
    # A proof-search transition is task-dependent; the run-level provenance must exist even when
    # theorem search correctly abstains on answer synthesis.
    started = next(
        event for event in agent.last_state.event_log if event["event_type"] == "agent_loop_started"
    )
    assert started["payload"]["run_metadata"]["training_eligible"] is False


def test_benchmark_execution_defaults_to_nontraining_when_metadata_is_absent() -> None:
    from math_research_agent.benchmark.runner import BenchmarkRunner

    agent = MathResearchAgent(AgentConfig())
    case = BenchmarkCase(
        id="eval-default-nontraining",
        source="local-eval",
        split="test",
        problem_text="Find counterexample to all odd numbers are prime.",
    )
    BenchmarkRunner(lambda: agent, capture_agent_reports=False).run([case])
    assert agent.last_state is not None
    assert agent.last_state.run_metadata["training_eligible"] is False


def test_direct_validator_rejects_duplicate_authority_keys() -> None:
    case = _external_case("mini-authority-dup", "Find all integers n such that n^2=36.")
    authority = _authority_for(case)
    result = validate_heldout_completeness_slice(
        [case], authoritative_index=[authority, authority], minimum_cases=1
    )
    assert result.valid is False
    assert result.provenance_verified is False
    assert any("duplicate source/upstream ids" in error for error in result.errors)


def test_completeness_backend_cannot_launder_spurious_candidate_members_across_modules() -> None:
    from math_research_agent.math_tools.synthesis_tool import symbolically_check_answer_candidate

    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    assert problem.research_contract is not None
    # Mirror the real deterministic-synthesis envelope, but deliberately include one spurious
    # member. Adapter provenance is admitted together with the candidate, not patched in later.
    shell = HypothesisProposal(
        claim="The complete integer solution candidate is {-1, 1, 2}.",
        candidate_answer="{-1, 1, 2}",
        candidate_kind="finite_integer_polynomial_system_candidate",
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="verify members then absence",
        tests_to_run=["candidate_symbolic_check"],
        structured_data={
            "adapter": "generic_univariate_polynomial_system",
            "candidate_values": [-1, 1, 2],
            "discovery_is_evidence": False,
        },
    )
    hypothesis = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[shell]),
        first_id=1,
        source="deterministic_candidate_synthesis",
        require_minimum=1,
        context=None,
        allow_legacy_text=True,
    )[0]

    result = symbolically_check_answer_candidate(hypothesis)
    hypothesis.experiments.append(result)
    assert result.status.value == "counterexample_found"
    assert result.output_data["candidate_counterexample_validated"] is True
    # A superset can have an empty complement, but it is not the exact solution set. The positive
    # evidence gate must therefore prevent PBAE from turning completeness-only closure into a
    # resolved answer.
    assert ProofByAbsenceEngine.should_run(problem, hypothesis) is False
