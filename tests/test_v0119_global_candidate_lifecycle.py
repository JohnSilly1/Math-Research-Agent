from __future__ import annotations

import json
from pathlib import Path
import threading

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    DevilAttackVector,
    ExperimentResult,
    ExperimentStatus,
    HypothesisStatus,
    SemanticConventions,
    LinearFunctionConvention,
    RunStopReason,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.llm.schemas import (
    ConciseDevilAdvocateAttackProposal,
    FunctionFamilyProposal,
    FunctionFamilySetCandidateProposal,
    FormulaCandidateProposal,
    HypothesisProposal,
    HypothesisProposalBatch,
    IntegerSetCandidateProposal,
    FunctionFamilyHypothesisProposalBatch,
    ProblemAnalysisProposal,
    StrategyProposalBatch,
)
from math_research_agent.llm.telemetry import LLMUsageSnapshot
from math_research_agent.proof_search.absence import (
    AdversarialSelfDebate,
    ProofByAbsenceEngine,
)
from math_research_agent.research.candidate_contradictions import (
    CandidateContradictionPropagator,
)
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata


PILOT_PATH = Path(__file__).parents[1] / "benchmarks" / "imo_canary_3.jsonl"


def _shell(problem, claim: str) -> HypothesisProposal:
    assert problem.research_contract is not None
    return HypothesisProposal(
        claim=claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="test route",
        tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
    )


def _admit(problem, candidate, claim: str, *, first_id: int):
    return HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[_shell(problem, claim)]),
        first_id=first_id,
        source="v0119_test",
        require_minimum=1,
        context=None,
        structured_candidates=[candidate],
        allow_legacy_text=False,
    )[0]


def _exact_witness_result(
    hypothesis_id: str,
    *,
    kind: str,
    payload: dict[str, object],
) -> ExperimentResult:
    return ExperimentResult(
        id=f"E-{hypothesis_id}-exact-witness",
        hypothesis_id=hypothesis_id,
        tool_name="symbolic_exact_witness",
        status=ExperimentStatus.SYMBOLIC_SUPPORT,
        verification_level=VerificationLevel.SYMBOLIC,
        output_data={
            "solution_witnesses_validated": True,
            "validated_solution_witnesses": [{"kind": kind, "payload": payload}],
            "verified_obligations": [
                "candidate_sufficiency",
                "candidate_satisfaction",
                "side_conditions",
            ],
            "obligation_levels": {
                "candidate_sufficiency": 4,
                "candidate_satisfaction": 4,
                "side_conditions": 4,
            },
        },
    )


def test_exact_integer_witness_refutes_narrower_candidate_and_skips_pbae() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=3 or n=7.")
    narrow = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[3]),
        "The complete set is {3}.",
        first_id=1,
    )
    broad = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[3, 7]),
        "The complete set is {3,7}.",
        first_id=2,
    )
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[narrow, broad],
    )
    state.add_experiment_result(
        _exact_witness_result(broad.id, kind="integer_solution", payload={"value": 7})
    )

    before_evidence = narrow.evidence_count
    results = CandidateContradictionPropagator().propagate(state)

    assert len(results) == 1
    assert results[0].hypothesis_id == narrow.id
    assert results[0].output_data["derived_evidence"] is True
    assert results[0].output_data["compute_units"] == 0
    assert narrow.status is HypothesisStatus.REFUTED
    assert narrow.evidence_count == before_evidence
    assert ProofByAbsenceEngine.should_run(problem, narrow) is False
    assert broad.status is not HypothesisStatus.REFUTED


def test_cross_candidate_propagation_is_idempotent() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=3 or n=7.")
    narrow = _admit(problem, IntegerSetCandidateProposal(integer_values=[3]), "{3}", first_id=1)
    broad = _admit(problem, IntegerSetCandidateProposal(integer_values=[3, 7]), "{3,7}", first_id=2)
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[narrow, broad],
    )
    state.add_experiment_result(
        _exact_witness_result(broad.id, kind="integer_solution", payload={"value": 7})
    )
    propagator = CandidateContradictionPropagator()

    assert len(propagator.propagate(state)) == 1
    assert propagator.propagate(state) == []
    assert sum(
        item.output_data.get("cross_candidate_contradiction") is True
        for item in state.experiment_results
    ) == 1


def test_mutual_exact_witnesses_refute_both_incomplete_candidates_without_order_bias() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=3 or n=7.")
    first = _admit(problem, IntegerSetCandidateProposal(integer_values=[3]), "{3}", first_id=1)
    second = _admit(problem, IntegerSetCandidateProposal(integer_values=[7]), "{7}", first_id=2)
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[first, second],
    )
    state.add_experiment_result(
        _exact_witness_result(first.id, kind="integer_solution", payload={"value": 3})
    )
    state.add_experiment_result(
        _exact_witness_result(second.id, kind="integer_solution", payload={"value": 7})
    )

    results = CandidateContradictionPropagator().propagate(state)

    assert {item.hypothesis_id for item in results} == {first.id, second.id}
    assert first.status is HypothesisStatus.REFUTED
    assert second.status is HypothesisStatus.REFUTED


def test_equivalent_candidates_do_not_refute_each_other() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=3.")
    first = _admit(problem, IntegerSetCandidateProposal(integer_values=[3]), "{3}", first_id=1)
    second = _admit(problem, IntegerSetCandidateProposal(integer_values=[3]), "n=3", first_id=2)
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[first, second],
    )
    state.add_experiment_result(
        _exact_witness_result(second.id, kind="integer_solution", payload={"value": 3})
    )

    assert CandidateContradictionPropagator().propagate(state) == []
    assert first.status is not HypothesisStatus.REFUTED


def test_sampled_survival_is_not_promoted_to_cross_candidate_witness() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=3 or n=7.")
    narrow = _admit(problem, IntegerSetCandidateProposal(integer_values=[3]), "{3}", first_id=1)
    broad = _admit(problem, IntegerSetCandidateProposal(integer_values=[3, 7]), "{3,7}", first_id=2)
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[narrow, broad],
    )
    sampled = _exact_witness_result(broad.id, kind="integer_solution", payload={"value": 7})
    sampled.verification_level = VerificationLevel.SAMPLED_TESTS
    state.add_experiment_result(sampled)

    assert CandidateContradictionPropagator().propagate(state) == []
    assert narrow.status is not HypothesisStatus.REFUTED


def _functional_problem():
    case = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[2])
    return ProblemAnalyzer().analyze(
        case["problem_text"],
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )


def test_symbolic_function_witness_refutes_empty_family_candidate_before_pbae() -> None:
    problem = _functional_problem()
    empty = _admit(
        problem,
        FunctionFamilySetCandidateProposal(function_families=[]),
        "No non-linear solutions exist.",
        first_id=1,
    )
    cubic = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"])]
        ),
        "g(x)=2*x^3+c.",
        first_id=2,
    )
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[empty, cubic],
    )
    state.add_experiment_result(
        _exact_witness_result(
            cubic.id,
            kind="function_solution",
            payload={
                "function_name": "g",
                "variable": "x",
                "expression": "2*x**3",
                "parameters": {"c": "0"},
            },
        )
    )

    results = CandidateContradictionPropagator().propagate(state)

    assert len(results) == 1
    assert empty.status is HypothesisStatus.REFUTED
    assert empty.metadata["refuted_by_hypothesis_id"] == cubic.id
    assert ProofByAbsenceEngine.should_run(problem, empty) is False


def test_parameterized_family_nonmembership_is_not_guessed_from_syntax() -> None:
    problem = _functional_problem()
    target = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"])]
        ),
        "g(x)=2*x^3+c.",
        first_id=1,
    )
    source = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3+1")]
        ),
        "g(x)=2*x^3+1.",
        first_id=2,
    )
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[target, source],
    )
    state.add_experiment_result(
        _exact_witness_result(
            source.id,
            kind="function_solution",
            payload={"function_name": "g", "variable": "x", "expression": "2*x**3+1"},
        )
    )

    assert CandidateContradictionPropagator().propagate(state) == []
    assert target.status is not HypothesisStatus.REFUTED


def test_parameterized_family_constant_coefficient_contradiction_is_exact() -> None:
    problem = _functional_problem()
    target = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"])]
        ),
        "g(x)=2*x^3+c.",
        first_id=1,
    )
    source = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="-2*x**3")]
        ),
        "g(x)=-2*x^3.",
        first_id=2,
    )
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[target, source],
    )
    state.add_experiment_result(
        _exact_witness_result(
            source.id,
            kind="function_solution",
            payload={"function_name": "g", "variable": "x", "expression": "-2*x**3"},
        )
    )

    results = CandidateContradictionPropagator().propagate(state)

    assert len(results) == 1
    assert target.status is HypothesisStatus.REFUTED
    assert (
        results[0].output_data["containment_reason"]
        == "validated_function_solution_is_outside_candidate_families"
    )


def test_parameter_free_function_nonmembership_is_checked_symbolically() -> None:
    problem = _functional_problem()
    target = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3")]
        ),
        "g(x)=2*x^3.",
        first_id=1,
    )
    source = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="-2*x**3")]
        ),
        "g(x)=-2*x^3.",
        first_id=2,
    )
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[target, source],
    )
    state.add_experiment_result(
        _exact_witness_result(
            source.id,
            kind="function_solution",
            payload={"function_name": "g", "variable": "x", "expression": "-2*x**3"},
        )
    )

    results = CandidateContradictionPropagator().propagate(state)

    assert len(results) == 1
    assert target.status is HypothesisStatus.REFUTED


def test_exact_formula_point_refutes_competing_universal_formula() -> None:
    case = json.loads(PILOT_PATH.read_text(encoding="utf-8").splitlines()[1])
    problem = ProblemAnalyzer().analyze(case["problem_text"])
    wrong = _admit(
        problem,
        FormulaCandidateProposal(formula="floor(log(a,2))+2"),
        "The minimum is floor(log_2(a))+2.",
        first_id=1,
    )
    correct = _admit(
        problem,
        FormulaCandidateProposal(formula="floor(log(a,2))+1"),
        "The minimum is floor(log_2(a))+1.",
        first_id=2,
    )
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[wrong, correct],
    )
    state.add_experiment_result(
        ExperimentResult(
            id=f"E-{correct.id}-exact-point",
            hypothesis_id=correct.id,
            tool_name="exact_assignment_optimization",
            status=ExperimentStatus.PASSED,
            verification_level=VerificationLevel.SAMPLED_TESTS,
            output_data={
                "solution_witnesses_validated": True,
                "obligation_scope": "bounded_parameter_range_with_exhaustive_inner_domain",
                "exact_assignment_results": [{"a": 8, "actual": 4, "predicted": 4}],
                "validated_solution_witnesses": [
                    {
                        "kind": "formula_value",
                        "verification_level": int(VerificationLevel.BOUNDED_EXHAUSTIVE),
                        "payload": {"assignment": {"a": 8}, "value": 4},
                    }
                ],
            },
        )
    )

    results = CandidateContradictionPropagator().propagate(state)

    assert len(results) == 1
    assert wrong.status is HypothesisStatus.REFUTED
    assert results[0].verification_level is VerificationLevel.BOUNDED_EXHAUSTIVE


def test_forged_witness_outside_its_source_candidate_is_rejected() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=3 or n=7.")
    narrow = _admit(problem, IntegerSetCandidateProposal(integer_values=[3]), "{3}", first_id=1)
    source = _admit(problem, IntegerSetCandidateProposal(integer_values=[3]), "{3}", first_id=2)
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[narrow, source],
    )
    state.add_experiment_result(
        _exact_witness_result(source.id, kind="integer_solution", payload={"value": 7})
    )

    assert CandidateContradictionPropagator().propagate(state) == []
    assert narrow.status is not HypothesisStatus.REFUTED


def test_witness_expression_uses_safe_parser_and_never_executes_python(tmp_path: Path) -> None:
    problem = _functional_problem()
    empty = _admit(
        problem,
        FunctionFamilySetCandidateProposal(function_families=[]),
        "No solutions.",
        first_id=1,
    )
    source = _admit(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3")]
        ),
        "g(x)=2*x^3.",
        first_id=2,
    )
    marker = tmp_path / "should_not_exist"
    payload = {
        "function_name": "g",
        "variable": "x",
        "expression": f"__import__('pathlib').Path('{marker}').touch()",
    }
    state = TaskState(
        original_problem=problem.original_text,
        problem_spec=problem,
        hypotheses=[empty, source],
    )
    state.add_experiment_result(
        _exact_witness_result(source.id, kind="function_solution", payload=payload)
    )

    assert CandidateContradictionPropagator().propagate(state) == []
    assert not marker.exists()


def test_mutated_stored_typed_candidate_payload_fails_integrity_check() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n such that n=3.")
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[3]),
        "{3}",
        first_id=1,
    )
    hypothesis.metadata["typed_candidate"]["integer_values"] = [7]

    assert (
        typed_candidate_from_metadata(
            hypothesis.metadata,
            candidate_answer=hypothesis.candidate_answer,
            candidate_kind=hypothesis.candidate_kind,
            fallback_claim=hypothesis.claim,
        )
        is None
    )


class _UsageFailureProvider:
    def __init__(self, *, increment_request: bool = True) -> None:
        self.calls = 0
        self.increment_request = increment_request
        self._usage = LLMUsageSnapshot()

    def usage_snapshot(self) -> LLMUsageSnapshot:
        return self._usage

    async def complete_text(self, prompt: str) -> str:
        raise AssertionError(prompt)

    async def complete_json(self, prompt: str, schema):
        del prompt, schema
        self.calls += 1
        if self.increment_request:
            self._usage = LLMUsageSnapshot(api_requests=self._usage.api_requests + 1)
        raise RuntimeError("finish_reason='length', token_exhausted=true")


class _ConciseSuccessProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.schema_names: list[str] = []
        self.prompts: list[str] = []

    async def complete_text(self, prompt: str) -> str:
        raise AssertionError(prompt)

    async def complete_json(self, prompt: str, schema):
        self.calls += 1
        self.schema_names.append(schema.__name__)
        self.prompts.append(prompt)
        return schema.model_validate(
            ConciseDevilAdvocateAttackProposal(
                attack_vector=DevilAttackVector.ALTERNATIVE_STRUCTURE,
                attack_hypothesis="A second exact branch may exist.",
                refutation_obligation="Prove the branch split exhaustive.",
            ).model_dump(mode="json")
        )


class _TwoRequestSuccessProvider(_ConciseSuccessProvider):
    def __init__(self) -> None:
        super().__init__()
        self._usage = LLMUsageSnapshot()

    def usage_snapshot(self) -> LLMUsageSnapshot:
        return self._usage

    async def complete_json(self, prompt: str, schema):
        self._usage = LLMUsageSnapshot(api_requests=self._usage.api_requests + 2)
        return await super().complete_json(prompt, schema)


def _integer_problem_hypothesis():
    problem = ProblemAnalyzer().analyze("Find all integers n such that n^2=1.")
    hypothesis = _admit(
        problem,
        IntegerSetCandidateProposal(integer_values=[-1, 1]),
        "The complete set is {-1,1}.",
        first_id=1,
    )
    typed = typed_candidate_from_metadata(
        hypothesis.metadata,
        candidate_answer=hypothesis.candidate_answer,
        candidate_kind=hypothesis.candidate_kind,
        fallback_claim=hypothesis.claim,
    )
    assert typed is not None
    return problem, hypothesis, typed


def test_failed_llm_attack_counts_real_request_and_token_exhaustion() -> None:
    problem, hypothesis, typed = _integer_problem_hypothesis()
    provider = _UsageFailureProvider(increment_request=True)
    arena = AdversarialSelfDebate(
        attack_count=5,
        llm_provider=provider,
        llm_enabled=True,
        llm_max_tokens=768,
    )

    attacks = arena.generate(problem, hypothesis, typed)

    assert len(attacks) == 5
    assert provider.calls == 1
    assert arena.llm_attempts == 1
    assert arena.llm_provider_invocations == 1
    assert arena.llm_requests == 1
    assert arena.llm_successful_requests == 0
    assert arena.llm_failed_requests == 1
    assert arena.llm_token_exhausted_requests == 1


def test_preflight_provider_failure_is_not_mislabeled_as_api_request() -> None:
    problem, hypothesis, typed = _integer_problem_hypothesis()
    provider = _UsageFailureProvider(increment_request=False)
    arena = AdversarialSelfDebate(
        attack_count=5,
        llm_provider=provider,
        llm_enabled=True,
        llm_max_tokens=768,
    )

    arena.generate(problem, hypothesis, typed)

    assert arena.llm_provider_invocations == 1
    assert arena.llm_requests == 0
    assert arena.llm_failed_requests == 0
    assert arena.llm_token_exhausted_requests == 0


def test_paid_debate_uses_one_compact_schema_and_one_provider_call() -> None:
    problem, hypothesis, typed = _integer_problem_hypothesis()
    provider = _ConciseSuccessProvider()
    arena = AdversarialSelfDebate(
        attack_count=5,
        llm_provider=provider,
        llm_enabled=True,
        llm_max_tokens=768,
    )

    attacks = arena.generate(problem, hypothesis, typed)

    assert provider.calls == 1
    assert provider.schema_names == ["ConciseDevilAdvocateAttackProposal"]
    assert len(provider.prompts[0]) < 4_000
    assert any(item.source == "llm" for item in attacks)
    assert arena.llm_requests == 1
    assert arena.llm_successful_requests == 1
    assert arena.llm_failed_requests == 0


def test_success_after_response_format_fallback_splits_request_outcomes() -> None:
    problem, hypothesis, typed = _integer_problem_hypothesis()
    provider = _TwoRequestSuccessProvider()
    arena = AdversarialSelfDebate(
        attack_count=5,
        llm_provider=provider,
        llm_enabled=True,
        llm_max_tokens=768,
    )

    arena.generate(problem, hypothesis, typed)

    assert arena.llm_provider_invocations == 1
    assert arena.llm_requests == 2
    assert arena.llm_successful_requests == 1
    assert arena.llm_failed_requests == 1


class _ContradictoryFunctionalProvider:
    """Five-call provider with one empty and two equivalent constructive candidates."""

    name = "v0119-cross-candidate-fake"
    model = "typed-lifecycle-test-model"

    def __init__(self) -> None:
        self.calls = 0
        self.roles: list[str] = []
        self._lock = threading.Lock()

    def usage_snapshot(self) -> LLMUsageSnapshot:
        return LLMUsageSnapshot(api_requests=self.calls)

    async def complete_json(self, prompt: str, schema):
        with self._lock:
            self.calls += 1
        if schema is ProblemAnalysisProposal:
            return schema.model_validate(
                {
                    "domain": "algebra",
                    "objects": ["function g:R->R"],
                    "assumptions": [],
                    "constraints": ["for all real x,y,z"],
                    "target_claim": "Find all functions satisfying the equation.",
                    "requested_output": "all functions",
                    "recommended_tools": ["candidate_symbolic_check"],
                    "ambiguities": [],
                }
            )
        if schema is StrategyProposalBatch:
            return schema.model_validate(
                {
                    "strategies": [
                        {
                            "name": "typed candidate verification",
                            "description": "Verify explicit admitted candidates.",
                            "tools": [
                                "candidate_falsification",
                                "candidate_symbolic_check",
                            ],
                        }
                    ]
                }
            )
        if schema is FunctionFamilyHypothesisProposalBatch:
            request = json.loads(prompt)
            role = request["input"]["generation_context"]["role"]
            with self._lock:
                self.roles.append(role)
            if role == "direct":
                claim = "No non-linear solutions exist."
                families: list[dict[str, object]] = []
            else:
                claim = "The candidate families are the two cubic families."
                families = [
                    {
                        "expression": "2*x**3+c",
                        "parameters": ["c"],
                        "constraints": [],
                    },
                    {
                        "expression": "-2*x**3+c",
                        "parameters": ["c"],
                        "constraints": [],
                    },
                ]
            return schema.model_validate(
                {
                    "hypotheses": [
                        {
                            "claim": claim,
                            "candidate": {
                                "kind": "function_family_set",
                                "function_families": families,
                            },
                            "proof_obligations": [
                                "candidate_satisfaction",
                                "side_conditions",
                                "candidate_completeness",
                            ],
                            "proposed_proof_route": "verify the typed candidate",
                            "tests_to_run": [
                                "candidate_falsification",
                                "candidate_symbolic_check",
                            ],
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected schema: {schema.__name__}")

    async def complete_text(self, prompt: str) -> str:
        raise AssertionError("complete_text must not be called")


def test_end_to_end_cross_candidate_witness_refutes_empty_before_tools_and_pbae() -> None:
    provider = _ContradictoryFunctionalProvider()
    config = AgentConfig(
        llm_enabled=True,
        llm_hypothesis_min=1,
        llm_hypothesis_max=1,
        swarm_enabled=True,
        swarm_agent_count=3,
        swarm_max_concurrent=3,
        swarm_hypotheses_per_agent=1,
        iterative_refinement_enabled=True,
        max_iterations=3,
        verification_cascade_enabled=True,
        proof_by_absence_enabled=True,
        proof_by_absence_llm_attacks_enabled=False,
        budget_exploration_epsilon=1.0,
        max_run_seconds=30.0,
    )

    report = MathResearchAgent(config, llm_provider=provider).run(
        _functional_problem().original_text,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )

    assert provider.calls == 5
    assert sorted(provider.roles) == ["direct", "falsifier", "symbolic"]
    assert report.swarm_summary.deduplicated_candidates == 2
    typed_by_id = {
        hypothesis.id: typed_candidate_from_metadata(
            hypothesis.metadata,
            candidate_answer=hypothesis.candidate_answer,
            candidate_kind=hypothesis.candidate_kind,
            fallback_claim=hypothesis.claim,
        )
        for hypothesis in report.hypotheses
    }
    empty = next(
        hypothesis
        for hypothesis in report.hypotheses
        if typed_by_id[hypothesis.id] is not None
        and not typed_by_id[hypothesis.id].families
    )
    cubic = next(
        hypothesis
        for hypothesis in report.hypotheses
        if typed_by_id[hypothesis.id] is not None
        and typed_by_id[hypothesis.id].families
    )
    assert empty.status is HypothesisStatus.REFUTED
    assert empty.metadata["refuted_by_hypothesis_id"] == cubic.id
    assert not any(
        experiment.hypothesis_id == empty.id
        and experiment.tool_name != "cross_candidate_contradiction"
        for experiment in report.experiments
    )
    assert [summary.hypothesis_id for summary in report.proof_by_absence_summaries] == [
        cubic.id
    ]
    assert report.run_metrics.evidence_records == 4
    assert report.run_metrics.experiments_run == 3
    assert report.run_metrics.tool_calls == 3
    assert report.run_metrics.derived_evidence_results == 1
    assert report.run_metrics.cross_candidate_refutations == 1
    assert report.run_metrics.proof_by_absence_runs == 1
    assert report.run_metrics.stop_reason is RunStopReason.EVIDENCE_FRONTIER_SATURATED
    assert "2*x**3" in report.final_answer
