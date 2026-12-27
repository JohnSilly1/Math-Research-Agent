from __future__ import annotations

import asyncio
import json
import threading

import pytest

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    Hypothesis,
    MathDomain,
    ProblemTaskKind,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.llm.schemas import HypothesisProposal
from math_research_agent.research.candidate_synthesis import (
    CandidateValidationError,
    CandidateValidator,
    DeterministicCandidateSynthesizer,
)
from math_research_agent.research.budget_allocator import BudgetAllocator
from math_research_agent.research.critic import Critic
from math_research_agent.research.experiment_runner import ExperimentRunner
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.hypothesis_swarm import HypothesisSwarm
from math_research_agent.research.problem_analyzer import ProblemAnalyzer


FLOOR_SUM = (
    "For a given positive integer N, Henry writes the quotient of ab divided by N+1 "
    "on the board for each integer pair (a,b) where 1<=a,b<=N. Find all N such that "
    "the sum of the N^2 numbers Henry wrote on the board is (N^3-N^2+2)/4."
)

PERMUTATION_MINIMUM = (
    "Given a positive integer a, let pi:{1,2,...,a}->{1,2,...,a} be a bijection. "
    "Find the minimum possible value of sum from i=1 to a of floor(pi(i)/i)."
)

FUNCTIONAL_EQUATION = (
    "Find all functions g:R->R which are not linear and satisfy "
    "4g(x^{2}y+y^{2}z+z^{2}x)-(g(y)-g(x))(g(z)-g(y))(g(x)-g(z))="
    "4g(xy^{2}+yz^{2}+zx^{2}) for all real numbers x,y,z."
)


def test_problem_decomposer_builds_executable_contracts_and_structural_domains() -> None:
    analyzer = ProblemAnalyzer()

    floor_problem = analyzer.analyze(FLOOR_SUM)
    permutation_problem = analyzer.analyze(PERMUTATION_MINIMUM)
    functional_problem = analyzer.analyze(FUNCTIONAL_EQUATION)

    assert floor_problem.task_kind is ProblemTaskKind.FIND_ALL
    assert floor_problem.domain is MathDomain.NUMBER_THEORY
    assert floor_problem.research_contract is not None
    assert floor_problem.research_contract.requires_concrete_answer is True
    assert set(floor_problem.research_contract.required_obligations) == {
        "candidate_sufficiency",
        "candidate_necessity",
        "candidate_completeness",
    }

    assert permutation_problem.task_kind is ProblemTaskKind.OPTIMIZE_MIN
    assert permutation_problem.domain is MathDomain.COMBINATORICS
    assert permutation_problem.research_contract is not None
    assert permutation_problem.research_contract.required_obligations == [
        "global_lower_bound",
        "attainment",
    ]

    assert functional_problem.task_kind is ProblemTaskKind.FUNCTIONAL_EQUATION
    assert functional_problem.domain is MathDomain.ALGEBRA
    assert functional_problem.research_contract is not None
    assert "candidate_completeness" in functional_problem.research_contract.required_obligations


def test_candidate_validator_rejects_question_echo_but_accepts_declarative_optimum() -> None:
    problem = ProblemAnalyzer().analyze(PERMUTATION_MINIMUM)
    validator = CandidateValidator()

    echo = HypothesisProposal(
        claim=problem.target_claim,
        candidate_answer=problem.target_claim,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="Repeat the question.",
    )
    with pytest.raises(CandidateValidationError) as exc_info:
        validator.validate(problem, echo)
    assert "question_echo" in exc_info.value.errors

    declarative = HypothesisProposal(
        claim="For every positive integer a, the minimum possible value is floor(log_2(a))+1.",
        candidate_answer="floor(log_2(a))+1",
        candidate_kind="extremal_formula",
        proof_obligations=list(problem.research_contract.required_obligations),
        witness="A dyadic-layer permutation attains the bound.",
        proposed_proof_route="Prove the lower bound and construct an extremizer.",
    )
    validator.validate(problem, declarative)


def test_deterministic_synthesis_produces_concrete_non_echo_candidates() -> None:
    analyzer = ProblemAnalyzer()
    synthesizer = DeterministicCandidateSynthesizer()
    validator = CandidateValidator()

    expected = [
        (FLOOR_SUM, "{3}"),
        (PERMUTATION_MINIMUM, "floor(log_2(a)) + 1"),
        (FUNCTIONAL_EQUATION, "g(x) = 2*x^3 + c"),
    ]
    for text, answer_fragment in expected:
        problem = analyzer.analyze(text)
        proposals = synthesizer.generate(problem)
        assert proposals, text
        assert answer_fragment in (proposals[0].candidate_answer or "")
        assert proposals[0].claim != problem.target_claim
        validator.validate(problem, proposals[0])


def test_canary_synthesis_routes_to_candidate_tools_without_promoting_bounded_evidence() -> None:
    floor_agent = MathResearchAgent(
        AgentConfig(
            proof_search_enabled=True,
            proof_search_mode="hierarchical-dual",
            iterative_refinement_enabled=False,
        )
    )
    floor_report = floor_agent.run(FLOOR_SUM)

    assert floor_report.hypotheses[0].candidate_answer == "{3}"
    assert floor_report.proof_search_summary.supported is False
    assert {experiment.tool_name for experiment in floor_report.experiments} >= {
        "candidate_falsification",
        "candidate_symbolic_check",
    }
    assert floor_report.verification_level is VerificationLevel.SAMPLED_TESTS
    assert floor_report.claim_verdict is ClaimVerdict.SUPPORTED
    assert floor_report.hypotheses[0].verifier_results[-1].proof_available is False

    functional_agent = MathResearchAgent(
        AgentConfig(
            proof_search_enabled=True,
            iterative_refinement_enabled=False,
        )
    )
    functional_report = functional_agent.run(FUNCTIONAL_EQUATION)

    assert functional_report.verification_level is VerificationLevel.SYMBOLIC
    assert functional_report.claim_verdict is ClaimVerdict.UNRESOLVED
    verifier = functional_report.hypotheses[0].verifier_results[-1]
    assert verifier.supports_claim is False
    assert verifier.details["missing_obligations"] == ["candidate_completeness"]


def test_symbolic_candidate_validity_is_not_erased_by_missing_completeness() -> None:
    report = MathResearchAgent(
        AgentConfig(
            proof_search_enabled=True,
            iterative_refinement_enabled=False,
        )
    ).run(FUNCTIONAL_EQUATION)

    assert report.claim_verdict is ClaimVerdict.UNRESOLVED
    assert report.verification_level is VerificationLevel.SYMBOLIC
    assert report.candidate_validity_confidence == 0.75
    assert report.answer_completeness_confidence == 0.0
    assert report.confidence == 0.75
    assert report.obligation_confidence == {
        "candidate_satisfaction": 0.75,
        "side_conditions": 0.75,
        "candidate_completeness": 0.0,
    }


class _GenericToolProposalProvider:
    async def complete_text(self, prompt: str) -> str:
        return ""

    async def complete_json(self, prompt: str, schema):
        return schema.model_validate(
            {
                "hypotheses": [
                    {
                        "claim": (
                            "The complete non-linear solution families are "
                            "g(x)=2*x^3+c and g(x)=-2*x^3+c."
                        ),
                        "candidate": {
                            "kind": "function_family_set",
                            "function_families": [
                                {
                                    "function_name": "g",
                                    "variable": "x",
                                    "expression": "2*x**3+c",
                                    "parameters": ["c"],
                                    "constraints": [],
                                },
                                {
                                    "function_name": "g",
                                    "variable": "x",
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
                        "proposed_proof_route": "Substitute candidates and prove completeness.",
                        "tests_to_run": [
                            "symbolic_factorization",
                            "algebra_solve",
                            "inequality_rewrite",
                        ],
                    }
                ]
            }
        )


def test_research_contract_is_the_authority_for_tool_routing() -> None:
    problem = ProblemAnalyzer().analyze(FUNCTIONAL_EQUATION)
    engine = HypothesisEngine(
        _GenericToolProposalProvider(),
        llm_enabled=True,
        min_candidates=1,
        max_candidates=1,
    )
    hypothesis = engine.generate(problem)[0]

    assert hypothesis.tests_to_run == [
        "candidate_falsification",
        "candidate_symbolic_check",
    ]
    assert hypothesis.metadata["tool_route"]["rejected_incompatible"] == [
        "symbolic_factorization",
        "algebra_solve",
        "inequality_rewrite",
    ]

    # Defense in depth: even if a caller mutates the tool list after generation, both the budget
    # allocator and the runner re-apply the same contract policy.
    hypothesis.tests_to_run = [
        "symbolic_factorization",
        "algebra_solve",
        "inequality_rewrite",
    ]
    allocation = BudgetAllocator(AgentConfig()).allocate_one(
        [hypothesis],
        available_units=100,
        iteration=0,
        decision_index=0,
    )
    assert allocation.actions[0].request_name == "candidate_falsification"

    state = TaskState(original_problem=problem.original_text)
    state.problem_spec = problem
    state.add_hypothesis(hypothesis)
    results = ExperimentRunner(AgentConfig()).run(state, [hypothesis])
    assert [result.input_data["request_name"] for result in results] == [
        "candidate_falsification",
        "candidate_symbolic_check",
    ]


def test_zero_evidence_is_a_blocking_orchestration_failure() -> None:
    problem = ProblemAnalyzer().analyze("Find all integers n satisfying an unspecified relation.")
    state = TaskState(original_problem=problem.original_text)
    state.problem_spec = problem
    state.add_hypothesis(
        Hypothesis(
            id="H1",
            claim="No executable candidate was generated.",
            candidate_answer=None,
            domain=problem.domain,
            proof_obligations=list(problem.research_contract.required_obligations),
            metadata={
                "research_contract": problem.research_contract.model_dump(mode="json"),
                "candidate_executable": False,
            },
        )
    )

    report = Critic().review(state)

    blocking_ids = {issue.id for issue in report.issues if issue.blocking}
    assert "CI-H1-no-executable-candidate" in blocking_ids
    assert "CI-H1-zero-evidence" in blocking_ids
    assert report.summary != "No blocking critic issues found."


class _SlowStructuredProvider:
    timeout_seconds = 0.02

    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    async def complete_text(self, prompt: str) -> str:
        return ""

    async def complete_json(self, prompt: str, schema):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.05)
            payload = json.loads(prompt)
            role = payload["input"]["generation_context"]["role"]
            return schema.model_validate(
                {
                    "hypotheses": [
                        {
                            "claim": "n^3 - n is divisible by 6 for every integer n",
                            "proposed_proof_route": f"route-{role}",
                            "tests_to_run": ["bounded_integer_testing"],
                        }
                    ]
                }
            )
        finally:
            with self.lock:
                self.active -= 1


def test_swarm_deadline_never_leaves_background_provider_calls() -> None:
    provider = _SlowStructuredProvider()
    problem = ProblemAnalyzer().analyze(
        "Prove that n^3 - n is divisible by 6 for every integer n."
    )
    swarm = HypothesisSwarm(
        provider,
        llm_enabled=True,
        agent_count=2,
        max_concurrent=2,
        hypotheses_per_agent=1,
        timeout_seconds=0.01,
    )

    hypotheses, summary = swarm.generate(problem)

    assert hypotheses
    assert summary.deadline_exceeded is True
    assert summary.late_completed_agents == 2
    assert summary.background_calls_prevented is True
    assert provider.active == 0
    assert provider.max_active == 2


def test_agent_couples_swarm_deadline_to_single_provider_call_budget() -> None:
    provider = _SlowStructuredProvider()
    agent = MathResearchAgent(
        AgentConfig(
            llm_enabled=True,
            swarm_enabled=True,
            swarm_timeout_seconds=0.01,
        ),
        llm_provider=provider,
    )

    assert agent.hypothesis_swarm.timeout_seconds >= provider.timeout_seconds + 10.0
