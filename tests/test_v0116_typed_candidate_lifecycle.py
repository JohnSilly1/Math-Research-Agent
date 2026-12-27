from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    ExperimentResult,
    ExperimentStatus,
    HypothesisStatus,
    MathDomain,
    ProblemSpec,
    ProblemTaskKind,
    SideConditionSemantics,
    TypedCandidateRepresentation,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.llm.deepseek_provider import DeepSeekProvider
from math_research_agent.llm.schemas import (
    HypothesisProposal,
    HypothesisProposalBatch,
    StructuredHypothesisProposalBatch,
)
from math_research_agent.llm.sync import run_sync
from math_research_agent.math_tools.synthesis_tool import _functional_side_condition_status
from math_research_agent.math_tools.verifier import Verifier
from math_research_agent.reports.markdown_report import MarkdownReportWriter
from math_research_agent.research.candidate_identity import (
    candidate_identity_for_hypothesis,
    candidate_identity_for_typed_candidate,
    semantic_evidence_key,
)
from math_research_agent.research.candidate_synthesis import (
    CandidateValidationError,
    CandidateValidator,
)
from math_research_agent.research.critic import Critic
from math_research_agent.research.epistemic_arena import EpistemicArena
from math_research_agent.research.executable_frontier import evaluate_synthesis_frontier
from math_research_agent.research.experiment_runner import ExperimentRunner
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.hypothesis_swarm import HypothesisSwarm
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.problem_decomposer import ProblemDecomposer
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata


FUNCTIONAL_EQUATION = (
    "Find all functions g:R->R which is not a linear function and satisfies "
    "4g(x^{2}y+y^{2}z+z^{2}x)-(g(y)-g(x))(g(z)-g(y))(g(x)-g(z))="
    "4g(xy^{2}+yz^{2}+zx^{2}) for all real numbers x,y,z."
)

FLOOR_SUM = (
    "For a given positive integer N, Henry writes the quotient of ab divided by N+1 "
    "for each pair 1<=a,b<=N. Find all N such that the sum equals (N^3-N^2+2)/4."
)


def _proposal(problem, answer: str, *, claim: str | None = None) -> HypothesisProposal:
    assert problem.research_contract is not None
    return HypothesisProposal(
        claim=claim or f"The complete function-family candidate is {answer}.",
        candidate_answer=answer,
        candidate_kind="function_families",
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="verify the admitted typed candidate",
        tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
    )


def _admit(problem, answer: str, *, hypothesis_id: int, claim: str | None = None):
    engine = HypothesisEngine()
    return engine._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[_proposal(problem, answer, claim=claim)]),
        first_id=hypothesis_id,
        source="typed_lifecycle_test",
        require_minimum=1,
        context=None,
    )[0]


def test_live_function_family_shapes_are_typed_at_admission() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    answers = [
        "g(x)=c for all x, where c != 0",
        (
            "g(x)=C (constant, C in R, C != 0) or "
            "g(x)=2x+C (C in R, C != 0) or "
            "g(x)=-2x+C (C in R, C != 0)"
        ),
        "g(x)=2*x^3+c or g(x)=-2*x^3+c",
    ]

    admitted = [_admit(problem, answer, hypothesis_id=index + 1) for index, answer in enumerate(answers)]

    assert all(item.metadata["candidate_executable"] is True for item in admitted)
    assert all(
        item.metadata["typed_candidate"]["representation"]
        == TypedCandidateRepresentation.FUNCTION_FAMILY_SET.value
        for item in admitted
    )
    assert [len(item.metadata["typed_candidate"]["families"]) for item in admitted] == [1, 3, 2]


def test_function_family_identity_is_alpha_normalized_but_constraints_remain_semantic() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    validator = CandidateValidator()

    first = validator.validate(problem, _proposal(problem, "h(t)=a*t+b"))
    renamed = validator.validate(problem, _proposal(problem, "h(x)=c+d*x"))
    constrained = validator.validate(problem, _proposal(problem, "h(x)=c+d*x, c != 0"))

    assert first is not None and renamed is not None and constrained is not None
    assert candidate_identity_for_typed_candidate(first)[0] == candidate_identity_for_typed_candidate(renamed)[0]
    assert candidate_identity_for_typed_candidate(first)[0] != candidate_identity_for_typed_candidate(constrained)[0]


def test_typed_candidate_admission_rejects_mixed_functions_and_hostile_or_unbounded_syntax() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    validator = CandidateValidator()
    rejected = [
        "g(x)=x^2 or h(x)=x^3",
        "g(x)=__import__(os)",
        "g(x)=open(x)",
        "g(x)=x^1000001",
        "g(x)=" + "+".join(f"a{i}" for i in range(300)),
    ]

    for answer in rejected:
        with pytest.raises(CandidateValidationError):
            validator.validate(problem, _proposal(problem, answer))


def test_admitted_candidate_integrity_failure_is_fail_closed_before_tool_routing() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    hypothesis = _admit(problem, "g(x)=2*x^3+c or g(x)=-2*x^3+c", hypothesis_id=1)
    original_key, _ = candidate_identity_for_hypothesis(hypothesis)
    hypothesis.candidate_answer = "g(x)=x^2+c"

    mutated_key, payload = candidate_identity_for_hypothesis(hypothesis)
    assert mutated_key != original_key
    assert payload["answer_type"] == "typed_candidate_integrity_error"
    assert hypothesis.metadata["candidate_executable"] is False

    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(hypothesis)
    results = ExperimentRunner(AgentConfig()).run(state, [hypothesis])

    assert len(results) == 1
    assert results[0].tool_name == "candidate_validation"
    assert results[0].status is ExperimentStatus.FAILED
    assert not any(result.tool_name.startswith("candidate_") and result.tool_name != "candidate_validation" for result in results)


def test_mixed_function_candidates_use_one_typed_lifecycle_and_choose_maximum_obligation_coverage() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    assert problem.research_contract is not None
    assert problem.research_contract.side_conditions[0].semantics is SideConditionSemantics.AMBIGUOUS

    false_quadratic = _admit(problem, "g(x)=x^2+c", hypothesis_id=1)
    constant = _admit(problem, "g(x)=c, c != 0", hypothesis_id=2)
    affine = _admit(problem, "g(x)=2*x+c, c != 0 or g(x)=-2*x+c, c != 0", hypothesis_id=3)
    cubic = _admit(problem, "g(x)=2*x^3+c or g(x)=-2*x^3+c", hypothesis_id=4)

    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    for hypothesis in (false_quadratic, constant, affine, cubic):
        state.add_hypothesis(hypothesis)

    runner = ExperimentRunner(AgentConfig())
    verifier = Verifier()
    for hypothesis in list(state.hypotheses):
        results = runner.run(state, [hypothesis])
        if hypothesis is false_quadratic:
            assert len(results) == 1
            assert results[0].status is ExperimentStatus.COUNTEREXAMPLE_FOUND
        else:
            assert len(results) == 2
        state.add_verifier_result(verifier.verify(hypothesis))

    arena = EpistemicArena()
    competition = arena.compete(state.hypotheses, round_index=0)
    state.add_competition_round(competition)
    assert false_quadratic.status is HypothesisStatus.REFUTED
    assert constant.status is HypothesisStatus.TESTING
    assert affine.status is HypothesisStatus.TESTING
    assert cubic.status is HypothesisStatus.TESTING
    assert competition.leader_hypothesis_id == cubic.id

    constant_details = constant.verifier_results[-1].details
    cubic_details = cubic.verifier_results[-1].details
    assert "side_conditions" in constant_details["missing_obligations"]
    assert "side_conditions" not in cubic_details["missing_obligations"]
    assert cubic_details["missing_obligations"] == ["candidate_completeness"]

    critic_report = Critic().review(state)
    state.add_critic_report(critic_report)
    frontier = evaluate_synthesis_frontier(state.hypotheses)
    assert frontier.saturated is True

    report = MarkdownReportWriter().build(state)
    assert report.claim_verdict is ClaimVerdict.UNRESOLVED
    assert "2*x^3+c" in report.final_answer
    assert "Missing obligations: candidate_completeness" in report.final_answer
    assert "Side-condition contract:" in report.markdown
    assert "ambiguous" in report.markdown
    assert "x**2" in report.markdown  # refuted candidate and its counterexample remain auditable


def test_all_refuted_synthesis_candidates_keep_frontier_open_for_a_new_answer() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    hypothesis = _admit(problem, "g(x)=x^2+c", hypothesis_id=1)
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(hypothesis)
    ExperimentRunner(AgentConfig()).run(state, [hypothesis])
    state.add_verifier_result(Verifier().verify(hypothesis))
    EpistemicArena().update_statuses(state.hypotheses)

    frontier = evaluate_synthesis_frontier(state.hypotheses)
    assert hypothesis.status is HypothesisStatus.REFUTED
    assert frontier.saturated is False
    assert frontier.reason == "all_candidates_refuted"
    issues = Critic().review(state).issues
    assert any(issue.id.endswith("candidate-refuted") for issue in issues)
    assert not any("remain unverified" in issue.message for issue in issues)


def test_failed_or_unsupported_results_are_not_reused_as_evidence() -> None:
    problem = ProblemAnalyzer().analyze(FLOOR_SUM)
    hypothesis = HypothesisEngine().generate(problem)[0]
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(hypothesis)
    key = semantic_evidence_key(problem, hypothesis, "candidate_falsification")
    for index, status in enumerate((ExperimentStatus.FAILED, ExperimentStatus.UNSUPPORTED), start=1):
        state.experiment_results.append(
            ExperimentResult(
                id=f"E-stale-{index}",
                hypothesis_id=hypothesis.id,
                tool_name="candidate_falsification",
                status=status,
                output_data={"_semantic_evidence_key": key, "_evidence_reused": False},
            )
        )
    assert ExperimentRunner._cached_result(state, key) is None


class _PolicyAwareCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = json.dumps(
            {
                "hypotheses": [
                    {
                        "claim": "The complete solution set is {3}.",
                        "candidate": {
                            "kind": "integer_set",
                            "integer_values": [3],
                        },
                        "proof_obligations": [
                            "candidate_sufficiency",
                            "candidate_necessity",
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
        )
        return {
            "choices": [
                {
                    "message": {"content": content, "reasoning_content": ""},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }


class _PolicyAwareClient:
    def __init__(self) -> None:
        self.completions = _PolicyAwareCompletions()
        self.chat = SimpleNamespace(completions=self.completions)

    def close(self) -> None:
        return None


def test_swarm_stage_policy_lowers_reasoning_effort_without_mutating_provider_default() -> None:
    client = _PolicyAwareClient()
    provider = DeepSeekProvider(
        "test-key",
        model="test-model",
        client=client,
        max_tokens=8192,
        reasoning_effort="high",
        max_concurrent_requests=2,
        json_mode="prompt-only",
    )
    problem = ProblemAnalyzer().analyze(FLOOR_SUM)
    swarm = HypothesisSwarm(
        provider,
        llm_enabled=True,
        agent_count=2,
        max_concurrent=2,
        hypotheses_per_agent=1,
        reasoning_effort="medium",
    )

    _, summary = swarm.generate(problem)
    assert len(client.completions.calls) == 2
    assert all(call["extra_body"]["reasoning_effort"] == "medium" for call in client.completions.calls)
    assert all(call["max_tokens"] == 8192 for call in client.completions.calls)
    assert all(run.llm_diagnostics[0]["request_policy"] == "hypothesis_swarm" for run in summary.agent_runs)
    assert all(run.llm_diagnostics[0]["reasoning_effort_used"] == "medium" for run in summary.agent_runs)

    run_sync(provider.complete_json("{}", StructuredHypothesisProposalBatch))
    assert client.completions.calls[-1]["extra_body"]["reasoning_effort"] == "high"
    assert provider.reasoning_effort == "high"


def test_non_synthesis_prove_route_does_not_require_a_typed_candidate() -> None:
    problem = ProblemAnalyzer().analyze("Prove that n^3-n is divisible by 6 for every integer n.")
    hypothesis = HypothesisEngine().generate(problem)[0]
    assert problem.research_contract is not None
    assert problem.research_contract.requires_concrete_answer is False
    assert "typed_candidate" not in hypothesis.metadata or hypothesis.metadata["typed_candidate"] is None
    assert hypothesis.metadata["candidate_executable"] is True


def test_source_text_not_llm_interpretation_controls_task_and_side_condition_policy() -> None:
    decomposer = ProblemDecomposer()
    prove_source = ProblemSpec(
        original_text="Prove that n^3-n is divisible by 6.",
        domain=MathDomain.NUMBER_THEORY,
        target_claim="Find all functions satisfying an unrelated equation.",
        requested_output="all functions",
    )
    assert decomposer.decompose(prove_source).task_kind is ProblemTaskKind.PROVE

    find_source = ProblemSpec(
        original_text="Find all positive integers N satisfying N^2=9.",
        domain=MathDomain.NUMBER_THEORY,
        target_claim="Prove that the answer exists.",
        requested_output="proof",
    )
    assert decomposer.decompose(find_source).task_kind is ProblemTaskKind.FIND_ALL

    ambiguous = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    poisoned = ambiguous.model_copy(
        update={
            "assumptions": [
                "Linear function explicitly means g(x)=a*x through the origin."
            ]
        },
        deep=True,
    )
    repaired = decomposer.decompose(poisoned)
    assert repaired.research_contract is not None
    assert repaired.research_contract.side_conditions[0].semantics is SideConditionSemantics.AMBIGUOUS


def test_llm_target_claim_cannot_turn_a_correct_answer_into_a_question_echo() -> None:
    problem = ProblemAnalyzer().analyze(FLOOR_SUM).model_copy(
        update={"target_claim": "N = 3"},
        deep=True,
    )
    validator = CandidateValidator()
    proposal = HypothesisProposal(
        claim="The complete set is {3}.",
        candidate_answer="{3}",
        candidate_kind="finite_parameter_set",
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="verify",
        tests_to_run=["candidate_falsification"],
    )
    assert validator.validate(problem, proposal) is not None


def test_contract_obligations_override_llm_invented_gating_obligations() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    proposal = _proposal(problem, "g(x)=2*x^3+c or g(x)=-2*x^3+c").model_copy(
        update={
            "proof_obligations": [
                *problem.research_contract.required_obligations,
                "invented_unreachable_obligation",
            ]
        }
    )
    hypothesis = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[proposal]),
        first_id=1,
        source="test",
        require_minimum=1,
        context=None,
    )[0]
    assert hypothesis.proof_obligations == problem.research_contract.required_obligations
    assert hypothesis.metadata["proposed_extra_obligations"] == [
        "invented_unreachable_obligation"
    ]


def test_untrusted_structured_adapter_cannot_redirect_execution() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    proposal = _proposal(problem, "g(x)=2*x^3+c or g(x)=-2*x^3+c").model_copy(
        update={"structured_data": {"adapter": "floor_sum_n_plus_one"}}
    )
    hypothesis = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[proposal]),
        first_id=1,
        source="swarm_llm",
        require_minimum=1,
        context=None,
    )[0]
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(hypothesis)
    results = ExperimentRunner(AgentConfig()).run(state, [hypothesis])
    assert len(results) == 2
    assert results[0].tool_name == "candidate_falsification"
    assert results[1].tool_name == "candidate_symbolic_check"
    assert results[1].status is ExperimentStatus.SYMBOLIC_SUPPORT


def test_parameter_degeneracy_is_checked_before_certifying_nonlinearity() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    unconstrained = _admit(problem, "g(x)=p*x^2", hypothesis_id=1)
    constrained = _admit(problem, "g(x)=p*x^2, p != 0", hypothesis_id=2)
    fixed_cubic = _admit(problem, "g(x)=2*x^3+c", hypothesis_id=3)

    def families(hypothesis):
        typed = typed_candidate_from_metadata(
            hypothesis.metadata,
            candidate_answer=hypothesis.candidate_answer,
            candidate_kind=hypothesis.candidate_kind,
            fallback_claim=hypothesis.claim,
        )
        assert typed is not None
        return typed.families

    status_unconstrained, details_unconstrained = _functional_side_condition_status(
        unconstrained,
        families(unconstrained),
    )
    status_constrained, _ = _functional_side_condition_status(
        constrained,
        families(constrained),
    )
    status_cubic, _ = _functional_side_condition_status(
        fixed_cubic,
        families(fixed_cubic),
    )

    assert status_unconstrained == "ambiguous"
    assert details_unconstrained["family_affine_member_status"]["p0*x**2 [unconstrained]"] == "yes"
    assert status_constrained == "verified"
    assert status_cubic == "verified"


def test_unsupported_parameter_restrictions_are_not_silently_dropped() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    validator = CandidateValidator()
    for answer in (
        "g(x)=c, c is an integer",
        "g(x)=c, c in Z",
        "g(x)=c, c in (0,1)",
    ):
        with pytest.raises(CandidateValidationError):
            validator.validate(problem, _proposal(problem, answer))

    positive = validator.validate(problem, _proposal(problem, "g(x)=c, c > 0"))
    assert positive is not None
    assert positive.families[0].canonical_constraints == ["Gt(p0, 0)"]


def test_same_expression_with_different_constraints_cannot_hide_a_degenerate_family() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    hypothesis = _admit(
        problem,
        "g(x)=p*x^2 or g(x)=p*x^2, p != 0",
        hypothesis_id=1,
    )
    typed = typed_candidate_from_metadata(
        hypothesis.metadata,
        candidate_answer=hypothesis.candidate_answer,
        candidate_kind=hypothesis.candidate_kind,
        fallback_claim=hypothesis.claim,
    )
    assert typed is not None and len(typed.families) == 2
    status, details = _functional_side_condition_status(hypothesis, typed.families)
    assert status == "ambiguous"
    assert set(details["family_affine_member_status"].values()) == {"yes", "no"}


def test_parser_rejects_unmarked_alternative_instead_of_silently_dropping_it() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    validator = CandidateValidator()
    with pytest.raises(CandidateValidationError):
        validator.validate(
            problem,
            _proposal(problem, "g(x)=2*x^3+c, -2*x^3+c"),
        )
    admitted = validator.validate(
        problem,
        _proposal(problem, "g(x)=2*x^3+c or g(x)=-2*x^3+c"),
    )
    assert admitted is not None and len(admitted.families) == 2


def test_unsupported_typed_adapter_is_terminal_and_does_not_trigger_costly_prose_revisions() -> None:
    problem = ProblemAnalyzer().analyze(
        "Find all positive integers N satisfying N^2 = 9."
    )
    assert problem.research_contract is not None
    proposal = HypothesisProposal(
        claim="The complete set is {-3, 3}.",
        candidate_answer="{-3, 3}",
        candidate_kind="finite_parameter_set",
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="verify",
        tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
    )
    hypothesis = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[proposal]),
        first_id=1,
        source="test",
        require_minimum=1,
        context=None,
    )[0]
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(hypothesis)
    results = ExperimentRunner(AgentConfig()).run(state, [hypothesis])
    assert {result.status for result in results} == {ExperimentStatus.UNSUPPORTED}
    frontier = evaluate_synthesis_frontier([hypothesis])
    assert frontier.saturated is True
    assert frontier.reason == "no_compatible_verifier_adapter_for_typed_candidates"


def test_permutation_adapter_rejects_formula_arity_it_cannot_execute() -> None:
    problem = ProblemAnalyzer().analyze(
        "Given a positive integer a, let pi:{1,...,a}->{1,...,a} be a bijection. "
        "Find the minimum possible value of sum floor(pi(i)/i)."
    )
    validator = CandidateValidator()
    proposal = HypothesisProposal(
        claim="The minimum is a+b.",
        candidate_answer="a+b",
        candidate_kind="formula",
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="verify",
        tests_to_run=["candidate_falsification"],
    )
    with pytest.raises(CandidateValidationError) as exc:
        validator.validate(problem, proposal)
    assert "adapter_incompatible_formula_arity" in exc.value.errors
