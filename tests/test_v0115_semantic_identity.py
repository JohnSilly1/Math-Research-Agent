from __future__ import annotations

import json

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import Hypothesis, RunStopReason
from math_research_agent.core.task_state import TaskState
from math_research_agent.llm.schemas import HypothesisProposal, HypothesisProposalBatch
from math_research_agent.research.candidate_identity import (
    candidate_identity_for_proposal,
)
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


def _proposal(problem, *, claim: str, answer: str, kind: str) -> HypothesisProposal:
    assert problem.research_contract is not None
    return HypothesisProposal(
        claim=claim,
        candidate_answer=answer,
        candidate_kind=kind,
        proof_obligations=list(problem.research_contract.required_obligations),
        proposed_proof_route="verify the typed candidate",
        tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
    )


def test_candidate_identity_collapses_equivalent_answer_syntax() -> None:
    analyzer = ProblemAnalyzer()
    floor_problem = analyzer.analyze(FLOOR_SUM)
    floor_variants = [
        _proposal(
            floor_problem,
            claim="The solution set is {3}.",
            answer="{3}",
            kind="finite_parameter_set",
        ),
        _proposal(floor_problem, claim="The only solution is N=3.", answer="N = 3", kind="integer"),
        _proposal(floor_problem, claim="Exactly N=3 works.", answer="3", kind="value"),
    ]
    floor_keys = {
        candidate_identity_for_proposal(floor_problem, item)[0]
        for item in floor_variants
    }
    assert len(floor_keys) == 1

    optimization_problem = analyzer.analyze(PERMUTATION_MINIMUM)
    optimization_variants = [
        _proposal(
            optimization_problem,
            claim="The minimum is floor(log_2(a))+1.",
            answer="floor(log_2(a)) + 1",
            kind="formula",
        ),
        _proposal(
            optimization_problem,
            claim="The minimum equals 1+floor(log(a,2)).",
            answer="1 + floor(log(a, 2))",
            kind="extremal_formula",
        ),
    ]
    optimization_keys = {
        candidate_identity_for_proposal(optimization_problem, item)[0]
        for item in optimization_variants
    }
    assert len(optimization_keys) == 1

    functional_problem = analyzer.analyze(FUNCTIONAL_EQUATION)
    functional_variants = [
        _proposal(
            functional_problem,
            claim="The families are g(x)=2*x^3+c and g(x)=-2*x^3+c.",
            answer="g(x)=2*x^3+c or g(x)=-2*x^3+c",
            kind="function_families",
        ),
        _proposal(
            functional_problem,
            claim="The families are g(x)=C+2*x**3 and g(x)=C-2*x**3.",
            answer="g(x)=C+2*x**3 or g(x)=C-2*x**3",
            kind="families",
        ),
    ]
    functional_keys = {
        candidate_identity_for_proposal(functional_problem, item)[0]
        for item in functional_variants
    }
    assert len(functional_keys) == 1

    different_floor = _proposal(
        floor_problem,
        claim="The solution set is {3, 7}.",
        answer="{3, 7}",
        kind="finite_parameter_set",
    )
    assert candidate_identity_for_proposal(floor_problem, different_floor)[0] not in floor_keys

    different_optimization = _proposal(
        optimization_problem,
        claim="The minimum is floor(log_2(a))+2.",
        answer="floor(log_2(a)) + 2",
        kind="formula",
    )
    assert (
        candidate_identity_for_proposal(optimization_problem, different_optimization)[0]
        not in optimization_keys
    )


class _VariantSwarmProvider:
    async def complete_text(self, prompt: str) -> str:
        return ""

    async def complete_json(self, prompt: str, schema):
        payload = json.loads(prompt)
        role = payload["input"]["generation_context"]["role"]
        answer_by_role = {"direct": "{3}", "falsifier": "N = 3", "symbolic": "3"}
        answer = answer_by_role[role]
        return schema.model_validate(
            {
                "hypotheses": [
                    {
                        "claim": f"The complete solution set is represented by {answer}.",
                        "candidate": {
                            "kind": "integer_set",
                            "integer_values": [3],
                        },
                        "proof_obligations": [
                            "candidate_sufficiency",
                            "candidate_necessity",
                            "candidate_completeness",
                        ],
                        "proposed_proof_route": f"independent {role} route",
                        "tests_to_run": [
                            "candidate_falsification",
                            "candidate_symbolic_check",
                        ],
                    }
                ]
            }
        )


def test_swarm_merges_semantic_candidate_but_preserves_all_provenance() -> None:
    problem = ProblemAnalyzer().analyze(FLOOR_SUM)
    swarm = HypothesisSwarm(
        _VariantSwarmProvider(),
        llm_enabled=True,
        agent_count=3,
        max_concurrent=3,
        hypotheses_per_agent=1,
    )

    hypotheses, summary = swarm.generate(problem)

    assert summary.generated_candidates == 3
    assert summary.deduplicated_candidates == 1
    assert len(hypotheses) == 1
    hypothesis = hypotheses[0]
    assert set(hypothesis.metadata["swarm_agent_ids"]) == {
        "swarm-1",
        "swarm-2",
        "swarm-3",
    }
    assert len(hypothesis.metadata["alternative_proof_routes"]) == 2
    assert all(run.hypothesis_ids == ["H1"] for run in summary.agent_runs)


def test_evidence_cache_reuses_deterministic_tool_result_without_execution_charge() -> None:
    problem = ProblemAnalyzer().analyze(FLOOR_SUM)
    first = HypothesisEngine().generate(problem)[0]
    second_proposal = _proposal(
        problem,
        claim="The only positive integer solution is N=3.",
        answer="N = 3",
        kind="integer",
    )
    second = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[second_proposal]),
        first_id=2,
        source="test_fresh_admission",
        require_minimum=1,
        context=None,
    )[0]

    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(first)
    state.add_hypothesis(second)
    runner = ExperimentRunner(AgentConfig())

    first_results = runner.run(state, [first])
    second_results = runner.run(state, [second])

    assert len(first_results) == 2
    assert len(second_results) == 2
    assert all(result.output_data.get("_evidence_reused") is not True for result in first_results)
    assert all(result.output_data.get("_evidence_reused") is True for result in second_results)
    assert {
        result.output_data["_evidence_origin_experiment_id"] for result in second_results
    } == {result.id for result in first_results}
    tool_events = [
        event for event in state.event_log if event["event_type"] == "tool_call_logged"
    ]
    assert len(tool_events) == 2
    cache_events = [
        event for event in state.event_log if event["event_type"] == "evidence_cache_hit"
    ]
    assert len(cache_events) == 2


def test_synthesis_loop_stops_at_executable_frontier_before_prose_revision() -> None:
    agent = MathResearchAgent(
        AgentConfig(
            iterative_refinement_enabled=True,
            max_iterations=5,
            verification_cascade_enabled=True,
        )
    )

    report = agent.run(FLOOR_SUM)

    assert report.run_metrics.stop_reason is RunStopReason.EVIDENCE_FRONTIER_SATURATED
    assert report.run_metrics.iterations_completed == 1
    assert report.run_metrics.tool_calls == 2
    assert report.run_metrics.llm_calls == 0
    state = agent.last_state
    assert state is not None
    frontier_events = [
        event for event in state.event_log if event["event_type"] == "executable_frontier_evaluated"
    ]
    assert frontier_events[-1]["payload"]["saturated"] is True


class _ConcurrentDeepSeekCompletions:
    def __init__(self) -> None:
        from threading import Lock

        self._lock = Lock()
        self.calls: list[dict] = []

    def create(self, **kwargs):
        with self._lock:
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
                        "proposed_proof_route": "verify the typed candidate",
                        "tests_to_run": [
                            "candidate_falsification",
                            "candidate_symbolic_check",
                        ],
                    }
                ]
            }
        )
        return {
            "id": "swarm-response",
            "choices": [
                {
                    "message": {"content": content, "reasoning_content": ""},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 10,
                "total_tokens": 20,
            },
        }


class _ConcurrentDeepSeekClient:
    def __init__(self) -> None:
        from types import SimpleNamespace

        self.completions = _ConcurrentDeepSeekCompletions()
        self.chat = SimpleNamespace(completions=self.completions)

    def close(self) -> None:
        return None


def test_swarm_maps_provider_diagnostics_by_logical_context_not_sdk_thread() -> None:
    from math_research_agent.llm.deepseek_provider import DeepSeekProvider

    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=_ConcurrentDeepSeekClient(),
        max_concurrent_requests=3,
        json_mode="prompt-only",
    )
    problem = ProblemAnalyzer().analyze(FLOOR_SUM)
    swarm = HypothesisSwarm(
        provider,
        llm_enabled=True,
        agent_count=3,
        max_concurrent=3,
        hypotheses_per_agent=1,
    )

    _, summary = swarm.generate(problem)

    assert len(provider.call_records) == 3
    assert {record.context_id for record in provider.call_records} == {
        "swarm-1",
        "swarm-2",
        "swarm-3",
    }
    for run in summary.agent_runs:
        assert len(run.llm_diagnostics) == 1
        diagnostic = run.llm_diagnostics[0]
        assert diagnostic["context_id"] == run.agent_id
        assert diagnostic["answer_source"] == "content"
        assert diagnostic["contract_validated"] is True


def test_evidence_cache_does_not_reuse_across_different_candidates() -> None:
    problem = ProblemAnalyzer().analyze(FLOOR_SUM)
    first = HypothesisEngine().generate(problem)[0]
    different_proposal = _proposal(
        problem,
        claim="The complete solution set is {7}.",
        answer="{7}",
        kind="finite_parameter_set",
    ).model_copy(update={"structured_data": {"candidate_values": [7]}})
    different = HypothesisEngine()._validated_hypotheses(
        problem,
        HypothesisProposalBatch(hypotheses=[different_proposal]),
        first_id=2,
        source="test_fresh_admission",
        require_minimum=1,
        context=None,
    )[0]

    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.add_hypothesis(first)
    state.add_hypothesis(different)
    runner = ExperimentRunner(AgentConfig())

    first_results = runner.run(state, [first])
    different_results = runner.run(state, [different])

    assert len(first_results) == 2
    assert len(different_results) == 1
    assert all(
        result.output_data.get("_evidence_reused") is not True
        for result in different_results
    )
    assert len(
        [event for event in state.event_log if event["event_type"] == "tool_call_logged"]
    ) == 3
