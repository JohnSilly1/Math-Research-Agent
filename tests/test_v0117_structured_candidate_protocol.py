from __future__ import annotations

import json
import threading

import pytest
import sympy as sp
from pydantic import ValidationError

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ExperimentStatus,
    LinearFunctionConvention,
    SemanticConventions,
    RunStopReason,
    TypedCandidateRepresentation,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.llm.prompts import hypothesis_generation_prompt
from math_research_agent.llm.schemas import (
    FunctionFamilyProposal,
    FunctionFamilyHypothesisProposalBatch,
    FunctionFamilySetCandidateProposal,
    HypothesisProposal,
    HypothesisProposalBatch,
    IntegerSetCandidateProposal,
    ParameterConstraintProposal,
    ProblemAnalysisProposal,
    StrategyProposalBatch,
    StructuredHypothesisProposalBatch,
)
from math_research_agent.math_tools.synthesis_tool import _functional_side_condition_status
from math_research_agent.math_tools.verifier import Verifier
from math_research_agent.research.candidate_identity import (
    candidate_identity_for_hypothesis,
    candidate_identity_for_typed_candidate,
    problem_identity,
)
from math_research_agent.research.candidate_synthesis import (
    CandidateValidationError,
    CandidateValidator,
)
from math_research_agent.research.experiment_runner import ExperimentRunner
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.hypothesis_swarm import HypothesisSwarm
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.typed_candidate import parameter_assignments
from math_research_agent.llm.telemetry import LLMUsageSnapshot


FUNCTIONAL_EQUATION = (
    "Find all functions g:R->R which is not a linear function and satisfies "
    "4g(x^{2}y+y^{2}z+z^{2}x)-(g(y)-g(x))(g(z)-g(y))(g(x)-g(z))="
    "4g(xy^{2}+yz^{2}+zx^{2}) for all real numbers x,y,z."
)

FLOOR_SUM = (
    "For a given positive integer N, Henry writes the quotient of ab divided by N+1 "
    "for each pair 1<=a,b<=N. Find all N such that the sum equals (N^3-N^2+2)/4."
)


def _shell(problem, *, claim: str = "The candidate is explicit.") -> HypothesisProposal:
    assert problem.research_contract is not None
    return HypothesisProposal(
        claim=claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="verify the structured candidate",
        tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
    )


def _admit_structured(problem, candidate, *, claim: str = "The candidate is explicit."):
    return HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[_shell(problem, claim=claim)]),
        first_id=1,
        source="structured_protocol_test",
        require_minimum=1,
        context=None,
        structured_candidates=[candidate],
        allow_legacy_text=False,
    )[0]


def _constant_candidate() -> FunctionFamilySetCandidateProposal:
    return FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(
                expression="c",
                parameters=["c"],
                constraints=[ParameterConstraintProposal(expression="c != 0")],
            )
        ]
    )


def test_generation_schema_is_tagged_and_has_no_free_text_candidate_answer() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    prompt = json.loads(hypothesis_generation_prompt(problem, minimum=1, maximum=1))
    schema_text = json.dumps(prompt["output_schema"], sort_keys=True)

    assert "candidate_answer" not in schema_text
    assert "function_family_set" in schema_text
    assert "function_families" in schema_text
    # Production prompts are task-specific: irrelevant candidate shapes are not exposed.
    assert "integer_set" not in schema_text
    assert "structured_classification" not in schema_text


def test_tagged_candidate_schema_rejects_cross_kind_payloads_and_boolean_integers() -> None:
    base = {
        "claim": "The complete set is empty.",
        "proof_obligations": [
            "candidate_sufficiency",
            "candidate_necessity",
            "candidate_completeness",
        ],
        "proposed_proof_route": "verify",
        "tests_to_run": ["candidate_falsification"],
    }
    with pytest.raises(ValidationError):
        StructuredHypothesisProposalBatch.model_validate(
            {
                "hypotheses": [
                    {
                        **base,
                        "candidate": {
                            "kind": "function_family_set",
                            "function_families": [],
                            "integer_values": [],
                        },
                    }
                ]
            }
        )
    with pytest.raises(ValidationError):
        IntegerSetCandidateProposal(integer_values=[True])

    assert IntegerSetCandidateProposal(integer_values=[]).integer_values == []
    assert FunctionFamilySetCandidateProposal(function_families=[]).function_families == []


def test_structured_materialization_is_authoritative_and_legacy_text_is_opt_in() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    structured = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"]),
            FunctionFamilyProposal(expression="-2*x**3+c", parameters=["c"]),
        ]
    )
    shell = _shell(problem)
    validator = CandidateValidator()

    admitted = validator.admit(
        problem,
        shell,
        structured_candidate=structured,
        allow_legacy_text=False,
    )
    assert admitted.source_mode == "structured_candidate"
    assert admitted.typed_candidate is not None
    assert admitted.typed_candidate.representation is TypedCandidateRepresentation.FUNCTION_FAMILY_SET
    assert len(admitted.typed_candidate.families) == 2

    with pytest.raises(CandidateValidationError, match="missing_structured_candidate"):
        validator.admit(problem, shell, allow_legacy_text=False)


def test_structured_family_validation_rejects_reserved_unknown_unused_and_contradictory_data() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    validator = CandidateValidator()
    rejected = [
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(expression="sin*x", parameters=["sin"])
            ]
        ),
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(expression="x+c+d", parameters=["c"])
            ]
        ),
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(expression="x+c", parameters=["c", "d"])
            ]
        ),
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="c*x**2",
                    parameters=["c"],
                    constraints=[
                        ParameterConstraintProposal(expression="c > 0"),
                        ParameterConstraintProposal(expression="c <= 0"),
                    ],
                )
            ]
        ),
    ]

    for candidate in rejected:
        with pytest.raises(CandidateValidationError):
            validator.admit(
                problem,
                _shell(problem),
                structured_candidate=candidate,
                allow_legacy_text=False,
            )


def test_structured_alpha_identity_and_constraint_namespace_are_consistent() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    validator = CandidateValidator()
    first = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(
                expression="a*x+b",
                parameters=["a", "b"],
                constraints=[ParameterConstraintProposal(expression="a != 0")],
            )
        ]
    )
    renamed = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(
                variable="t",
                expression="c+d*t",
                parameters=["c", "d"],
                constraints=[ParameterConstraintProposal(expression="d != 0")],
            )
        ]
    )

    admitted_first = validator.admit(
        problem,
        _shell(problem),
        structured_candidate=first,
        allow_legacy_text=False,
    ).typed_candidate
    admitted_renamed = validator.admit(
        problem,
        _shell(problem),
        structured_candidate=renamed,
        allow_legacy_text=False,
    ).typed_candidate
    assert admitted_first is not None and admitted_renamed is not None
    assert candidate_identity_for_typed_candidate(admitted_first)[0] == (
        candidate_identity_for_typed_candidate(admitted_renamed)[0]
    )
    family = admitted_first.families[0]
    assert family.parameter_constraints
    assert all(item.split()[0] in family.parameters for item in family.parameter_constraints)
    assert not any(name in family.parameter_constraints[0] for name in ("a", "b"))


def test_structured_candidate_integrity_ignores_prose_claim_but_not_candidate_fields() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    hypothesis = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"])
            ]
        ),
        claim="The candidate family is cubic.",
    )
    original_key, original_payload = candidate_identity_for_hypothesis(hypothesis)

    hypothesis.claim = "Equivalent prose describing the same admitted family."
    reworded_key, reworded_payload = candidate_identity_for_hypothesis(hypothesis)
    assert (reworded_key, reworded_payload) == (original_key, original_payload)
    assert hypothesis.metadata["candidate_executable"] is True

    hypothesis.candidate_answer = "g(x)=x**2"
    mutated_key, mutated_payload = candidate_identity_for_hypothesis(hypothesis)
    assert mutated_key != original_key
    assert mutated_payload["answer_type"] == "typed_candidate_integrity_error"
    assert hypothesis.metadata["candidate_executable"] is False


def test_semantic_convention_changes_side_condition_outcome_and_problem_identity() -> None:
    affine_problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    origin_problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.THROUGH_ORIGIN
        ),
    )
    assert problem_identity(affine_problem) != problem_identity(origin_problem)

    affine_hypothesis = _admit_structured(affine_problem, _constant_candidate())
    origin_hypothesis = _admit_structured(origin_problem, _constant_candidate())

    affine_state = TaskState(
        original_problem=affine_problem.original_text,
        problem_spec=affine_problem,
    )
    affine_state.add_hypothesis(affine_hypothesis)
    affine_results = ExperimentRunner(AgentConfig()).run(
        affine_state,
        [affine_hypothesis],
    )
    assert len(affine_results) == 1
    assert affine_results[0].status is ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert affine_results[0].output_data["falsified_obligations"] == ["side_conditions"]

    origin_state = TaskState(
        original_problem=origin_problem.original_text,
        problem_spec=origin_problem,
    )
    origin_state.add_hypothesis(origin_hypothesis)
    origin_results = ExperimentRunner(AgentConfig()).run(
        origin_state,
        [origin_hypothesis],
    )
    assert len(origin_results) == 2
    verifier = Verifier().verify(origin_hypothesis)
    assert verifier.details["missing_obligations"] == ["candidate_completeness"]


def test_explicit_empty_candidates_are_executable_not_parse_failures() -> None:
    floor_problem = ProblemAnalyzer().analyze(FLOOR_SUM)
    empty_integer = _admit_structured(
        floor_problem,
        IntegerSetCandidateProposal(integer_values=[]),
        claim="There are no admissible positive integers.",
    )
    floor_state = TaskState(
        original_problem=floor_problem.original_text,
        problem_spec=floor_problem,
    )
    floor_state.add_hypothesis(empty_integer)
    floor_results = ExperimentRunner(AgentConfig()).run(floor_state, [empty_integer])
    assert len(floor_results) == 1
    assert floor_results[0].status is ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert floor_results[0].counterexample["N"] == 3

    functional_problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    empty_functions = _admit_structured(
        functional_problem,
        FunctionFamilySetCandidateProposal(function_families=[]),
        claim="There are no admissible functions.",
    )
    functional_state = TaskState(
        original_problem=functional_problem.original_text,
        problem_spec=functional_problem,
    )
    functional_state.add_hypothesis(empty_functions)
    functional_results = ExperimentRunner(AgentConfig()).run(
        functional_state,
        [empty_functions],
    )
    assert [result.status for result in functional_results] == [
        ExperimentStatus.PASSED,
        ExperimentStatus.SYMBOLIC_SUPPORT,
    ]
    verifier = Verifier().verify(empty_functions)
    assert verifier.details["missing_obligations"] == ["candidate_completeness"]


def test_semantic_merge_retains_structured_candidate_provenance() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    first = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(expression="a*x+b", parameters=["a", "b"])
        ]
    )
    second = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(
                variable="t",
                expression="c+d*t",
                parameters=["c", "d"],
            )
        ]
    )
    hypotheses = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(
            hypotheses=[
                _shell(problem, claim="All affine functions are candidates."),
                _shell(problem, claim="The family is c+d*t."),
            ]
        ),
        first_id=1,
        source="structured_provenance_test",
        require_minimum=1,
        context=None,
        structured_candidates=[first, second],
        allow_legacy_text=False,
    )

    assert len(hypotheses) == 1
    variants = hypotheses[0].metadata["alternative_structured_candidate_proposals"]
    assert len(variants) == 2
    assert len(hypotheses[0].metadata["candidate_sources"]) == 2


def test_structured_candidate_survives_bad_prose_claim_with_audited_normalization() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    candidate = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"])
        ]
    )
    hypothesis = _admit_structured(
        problem,
        candidate,
        claim=problem.original_text,
    )

    assert hypothesis.claim.startswith("The proposed answer candidate is ")
    assert hypothesis.metadata["original_proposed_claim"] == problem.original_text
    assert "question_echo" in hypothesis.metadata["candidate_admission_diagnostics"]
    assert hypothesis.metadata["candidate_executable"] is True


def test_source_contract_not_llm_obligation_list_controls_gating() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    candidate = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"])
        ]
    )
    shell = _shell(problem).model_copy(update={"proof_obligations": []})
    hypothesis = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[shell]),
        first_id=1,
        source="obligation_policy_test",
        require_minimum=1,
        context=None,
        structured_candidates=[candidate],
        allow_legacy_text=False,
    )[0]

    assert hypothesis.proof_obligations == problem.research_contract.required_obligations
    assert set(hypothesis.metadata["proposed_missing_obligations"]) == set(
        problem.research_contract.required_obligations
    )
    assert hypothesis.metadata["candidate_executable"] is True


def test_partial_structured_batch_keeps_valid_candidate_and_audits_rejections() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    valid = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(expression="2*x**3+c", parameters=["c"])
        ]
    )
    invalid = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(expression="x+c+d", parameters=["c"])
        ]
    )
    engine = HypothesisEngine()
    hypotheses = engine._validated_hypotheses(
        problem,
        HypothesisProposalBatch(
            hypotheses=[
                _shell(problem, claim="A valid cubic family."),
                _shell(problem, claim="An invalid undeclared family."),
            ]
        ),
        first_id=1,
        source="partial_batch_test",
        require_minimum=1,
        context=None,
        structured_candidates=[valid, invalid],
        allow_legacy_text=False,
    )

    assert len(hypotheses) == 1
    assert engine.last_validation_errors == [
        "candidate[1]:typed_candidate_materialization_failed:undeclared_function_parameters"
    ]
    assert hypotheses[0].metadata["batch_validation_errors"] == engine.last_validation_errors


class _FiveCallFunctionalProvider:
    name = "five-call-fake"
    model = "structured-test-model"

    def __init__(self) -> None:
        self.calls = 0
        self.schemas: list[str] = []
        self._lock = threading.Lock()

    def usage_snapshot(self) -> LLMUsageSnapshot:
        return LLMUsageSnapshot(api_requests=self.calls)

    async def complete_json(self, prompt: str, schema):
        with self._lock:
            self.calls += 1
            self.schemas.append(schema.__name__)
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
                            "name": "typed cubic verification",
                            "description": "Verify explicit structured function families.",
                            "tools": [
                                "candidate_falsification",
                                "candidate_symbolic_check",
                            ],
                        }
                    ]
                }
            )
        if schema is FunctionFamilyHypothesisProposalBatch:
            return schema.model_validate(
                {
                    "hypotheses": [
                        {
                            "claim": "The candidate families are the two cubic families.",
                            "candidate": {
                                "kind": "function_family_set",
                                "function_families": [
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
                                ],
                            },
                            "proof_obligations": [
                                "candidate_satisfaction",
                                "side_conditions",
                                "candidate_completeness",
                            ],
                            "proposed_proof_route": "symbolically verify and seek completeness",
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


def test_end_to_end_functional_probe_uses_exactly_five_calls_and_no_revision() -> None:
    provider = _FiveCallFunctionalProvider()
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
        max_run_seconds=30.0,
    )
    report = MathResearchAgent(config, llm_provider=provider).run(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )

    assert provider.calls == 5
    assert provider.schemas.count("FunctionFamilyHypothesisProposalBatch") == 3
    assert report.run_metrics.llm_calls == 5
    assert report.run_metrics.llm_api_requests == 5
    assert report.run_metrics.tool_calls == 2
    assert report.run_metrics.stop_reason is RunStopReason.EVIDENCE_FRONTIER_SATURATED
    assert report.swarm_summary.deduplicated_candidates == 1
    assert all(not run.validation_errors for run in report.swarm_summary.agent_runs)
    assert "candidate_completeness" in report.known_gaps[0]


class _InvalidStructuredProvider:
    def __init__(self) -> None:
        self.calls = 0
        self._lock = threading.Lock()

    async def complete_json(self, prompt: str, schema):
        with self._lock:
            self.calls += 1
        payload = {
            "hypotheses": [
                {
                    "claim": "A malformed structured family candidate.",
                    "candidate": {
                        "kind": "function_family_set",
                        "function_families": [
                            {
                                "expression": "x+c+d",
                                "parameters": ["c"],
                                "constraints": [],
                            }
                        ],
                    },
                    "proof_obligations": [
                        "candidate_satisfaction",
                        "side_conditions",
                        "candidate_completeness",
                    ],
                    "proposed_proof_route": "verify",
                    "tests_to_run": [
                        "candidate_falsification",
                        "candidate_symbolic_check",
                    ],
                }
            ]
        }
        return schema.model_validate(payload)

    async def complete_text(self, prompt: str) -> str:
        raise AssertionError("complete_text must not be called")


def test_swarm_rejects_invalid_structured_roles_without_per_role_repairs() -> None:
    provider = _InvalidStructuredProvider()
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    swarm = HypothesisSwarm(
        provider,
        llm_enabled=True,
        agent_count=3,
        max_concurrent=3,
        hypotheses_per_agent=1,
        timeout_seconds=30.0,
    )

    hypotheses, summary = swarm.generate(problem)

    assert provider.calls == 3
    assert len(summary.agent_runs) == 3
    assert all(run.llm_calls == 1 for run in summary.agent_runs)
    assert all(run.status.value == "fallback" for run in summary.agent_runs)
    assert hypotheses
    assert all(hypothesis.metadata["candidate_executable"] is True for hypothesis in hypotheses)


def test_constraint_aware_sampling_handles_exact_rational_and_distant_intervals() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    exact = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="c*x**2",
                    parameters=["c"],
                    constraints=[ParameterConstraintProposal(expression="c = 1/2")],
                )
            ]
        ),
    )
    distant = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="c*x**2",
                    parameters=["c"],
                    constraints=[ParameterConstraintProposal(expression="c > 100")],
                )
            ]
        ),
    )

    exact_family = exact.metadata["typed_candidate"]["families"][0]
    distant_family = distant.metadata["typed_candidate"]["families"][0]
    from math_research_agent.core.schemas import TypedFunctionFamily

    exact_assignments = parameter_assignments(TypedFunctionFamily.model_validate(exact_family))
    distant_assignments = parameter_assignments(TypedFunctionFamily.model_validate(distant_family))
    assert exact_assignments == [{}]
    assert exact_family["expression"] == "x**2/2"
    assert exact_family["parameters"] == []
    assert distant_assignments
    assert all(assignment["p0"] > 100 for assignment in distant_assignments)


def test_rational_counterexample_residual_is_exact_and_not_integer_truncated() -> None:
    problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    hypothesis = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="c*x**2",
                    parameters=["c"],
                    constraints=[ParameterConstraintProposal(expression="c = 1/2")],
                )
            ]
        ),
    )
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(hypothesis)

    results = ExperimentRunner(AgentConfig()).run(state, [hypothesis])

    assert len(results) == 1
    assert results[0].status is ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert results[0].output_data["candidate_counterexample_validated"] is True
    witness = results[0].counterexample
    assert witness is not None
    assert witness["parameters"] == {}
    assert witness["residual"] == "-45/2"


def test_fixed_parameter_family_collapses_before_identity_and_symbolic_verification() -> None:
    problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    fixed = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="2*x**3+c*x**2",
                    parameters=["c"],
                    constraints=[ParameterConstraintProposal(expression="c = 0")],
                )
            ]
        ),
    )
    explicit = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3")]
        ),
    )

    assert candidate_identity_for_hypothesis(fixed)[0] == candidate_identity_for_hypothesis(explicit)[0]
    typed_family = fixed.metadata["typed_candidate"]["families"][0]
    assert typed_family["expression"] == "2*x**3"
    assert typed_family["parameters"] == []
    assert typed_family["canonical_constraints"] == []

    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(fixed)
    results = ExperimentRunner(AgentConfig()).run(state, [fixed])
    assert [result.status for result in results] == [
        ExperimentStatus.PASSED,
        ExperimentStatus.SYMBOLIC_SUPPORT,
    ]
    assert all(result.counterexample is None for result in results)


def test_structured_family_function_name_is_alpha_normalized_to_source_binder() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    assert problem.research_contract is not None
    assert problem.research_contract.target_function == "g"

    renamed = FunctionFamilySetCandidateProposal(
        function_families=[
            FunctionFamilyProposal(function_name="f", expression="2*x**3+c", parameters=["c"])
        ]
    )
    admitted = CandidateValidator().admit(
        problem,
        _shell(problem),
        structured_candidate=renamed,
        allow_legacy_text=False,
    )
    assert admitted.typed_candidate is not None
    assert {family.function_name for family in admitted.typed_candidate.families} == {"g"}


def test_function_family_admission_rejects_unproved_partial_real_domains() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    rejected_expressions = ["1/x", "sqrt(x)", "log(x)", "tan(x)"]
    for expression in rejected_expressions:
        candidate = FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression=expression)]
        )
        with pytest.raises(CandidateValidationError, match="unsupported_global_real_domain"):
            CandidateValidator().admit(
                problem,
                _shell(problem),
                structured_candidate=candidate,
                allow_legacy_text=False,
            )

    safe = FunctionFamilySetCandidateProposal(
        function_families=[FunctionFamilyProposal(expression="sin(x)+exp(x)")]
    )
    admitted = CandidateValidator().admit(
        problem,
        _shell(problem),
        structured_candidate=safe,
        allow_legacy_text=False,
    )
    assert admitted.typed_candidate is not None


def test_singleton_inequality_constraints_collapse_like_exact_equalities() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    bounded = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="2*x**3+c*x**2",
                    parameters=["c"],
                    constraints=[
                        ParameterConstraintProposal(expression="c >= 0"),
                        ParameterConstraintProposal(expression="c <= 0"),
                    ],
                )
            ]
        ),
    )
    explicit = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[FunctionFamilyProposal(expression="2*x**3")]
        ),
    )
    assert candidate_identity_for_hypothesis(bounded)[0] == candidate_identity_for_hypothesis(explicit)[0]


def test_constraint_sensitive_symbolic_residual_is_not_a_false_refutation() -> None:
    problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    hypothesis = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="2*x**3+floor(c)*x**2",
                    parameters=["c"],
                    constraints=[
                        ParameterConstraintProposal(expression="c > 0"),
                        ParameterConstraintProposal(expression="c < 1"),
                    ],
                )
            ]
        ),
    )
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(hypothesis)
    results = ExperimentRunner(AgentConfig()).run(state, [hypothesis])

    assert [result.status for result in results] == [
        ExperimentStatus.PASSED,
        ExperimentStatus.UNSUPPORTED,
    ]
    assert all(result.counterexample is None for result in results)
    assert "constraint-sensitive" in results[1].notes


def test_side_condition_degeneracy_checks_joint_constraint_satisfiability() -> None:
    problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    constrained = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="(a+b)*x**2+x+c",
                    parameters=["a", "b", "c"],
                    constraints=[
                        ParameterConstraintProposal(expression="a > 0"),
                        ParameterConstraintProposal(expression="b > 0"),
                    ],
                )
            ]
        ),
    )
    unconstrained = _admit_structured(
        problem,
        FunctionFamilySetCandidateProposal(
            function_families=[
                FunctionFamilyProposal(
                    expression="(a+b)*x**2+x+c",
                    parameters=["a", "b", "c"],
                )
            ]
        ),
    )

    from math_research_agent.core.schemas import TypedCandidate

    constrained_typed = TypedCandidate.model_validate(constrained.metadata["typed_candidate"])
    unconstrained_typed = TypedCandidate.model_validate(unconstrained.metadata["typed_candidate"])
    constrained_status, constrained_details = _functional_side_condition_status(
        constrained, list(constrained_typed.families)
    )
    unconstrained_status, unconstrained_details = _functional_side_condition_status(
        unconstrained, list(unconstrained_typed.families)
    )

    assert constrained_status == "verified"
    assert constrained_details["status"] == "verified"
    assert unconstrained_status == "violated"
    assert unconstrained_details["status"] == "violated"


def test_deterministic_functional_fallback_respects_linear_convention() -> None:
    affine_problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE
        ),
    )
    origin_problem = ProblemAnalyzer().analyze(
        FUNCTIONAL_EQUATION,
        semantic_conventions=SemanticConventions(
            linear_function=LinearFunctionConvention.THROUGH_ORIGIN
        ),
    )

    affine = HypothesisEngine(llm_enabled=False).generate(affine_problem)[0]
    origin = HypothesisEngine(llm_enabled=False).generate(origin_problem)[0]

    assert "c != 0" not in (affine.candidate_answer or "")
    assert "c != 0" in (origin.candidate_answer or "")
    assert len(affine.metadata["typed_candidate"]["families"]) == 2
    assert len(origin.metadata["typed_candidate"]["families"]) == 3
