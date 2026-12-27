from __future__ import annotations

from collections import defaultdict, deque

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import MathDomain, ProblemSpec, RunStopReason
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.problem_analyzer import ProblemAnalyzer


class QueueProvider:
    def __init__(self, responses: dict[str, list[dict]]) -> None:
        self.responses = defaultdict(deque)
        for name, values in responses.items():
            self.responses[name].extend(values)
        self.prompts: list[str] = []

    async def complete_text(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return ""

    async def complete_json(self, prompt: str, schema):
        self.prompts.append(prompt)
        return schema.model_validate(self.responses[schema.__name__].popleft())


def _three_hypotheses() -> dict:
    return {
        "hypotheses": [
            {
                "claim": "n^3 - n is divisible by 6 for every integer n",
                "assumptions": ["n is an integer"],
                "expected_consequences": ["sample survives"],
                "proposed_proof_route": "sample route",
                "tests_to_run": ["bounded_integer_testing"],
            },
            {
                "claim": "n^3 - n is divisible by 3 for every integer n",
                "assumptions": ["n is an integer"],
                "expected_consequences": ["sample survives"],
                "proposed_proof_route": "second sample route",
                "tests_to_run": ["bounded_integer_testing"],
            },
            {
                "claim": "n^3 - n is divisible by 2 for every integer n",
                "assumptions": ["n is an integer"],
                "expected_consequences": ["sample survives"],
                "proposed_proof_route": "third sample route",
                "tests_to_run": ["bounded_integer_testing"],
            },
        ]
    }


def test_hypothesis_engine_generates_three_validated_candidates() -> None:
    provider = QueueProvider({"HypothesisProposalBatch": [_three_hypotheses()]})
    problem = ProblemSpec(
        original_text="problem",
        domain=MathDomain.NUMBER_THEORY,
        target_claim="n^3 - n is divisible by 6 for every integer n",
    )

    hypotheses = HypothesisEngine(provider, llm_enabled=True).generate(problem)

    assert len(hypotheses) == 3
    assert [hypothesis.id for hypothesis in hypotheses] == ["H1", "H2", "H3"]
    assert all(hypothesis.metadata["source"] == "llm" for hypothesis in hypotheses)
    assert all("parsed_claim" in hypothesis.metadata for hypothesis in hypotheses)


def test_invalid_llm_problem_analysis_falls_back_deterministically() -> None:
    provider = QueueProvider(
        {
            "ProblemAnalysisProposal": [
                {
                    "domain": "number_theory",
                    "target_claim": "bad",
                    "requested_output": "proof",
                    "unexpected": "forbidden",
                }
            ]
        }
    )
    analyzer = ProblemAnalyzer(provider, llm_enabled=True)

    problem = analyzer.analyze(
        "Prove that n^3 - n is divisible by 6 for every integer n."
    )

    assert problem.target_claim == "n^3 - n is divisible by 6 for every integer n"
    assert analyzer.last_llm_error is not None


def test_iterative_critic_revision_runs_new_hypothesis_and_stops_cleanly() -> None:
    provider = QueueProvider(
        {
            "ProblemAnalysisProposal": [
                {
                    "domain": "number_theory",
                    "objects": ["integer n"],
                    "assumptions": ["n is an integer"],
                    "constraints": ["for every integer n"],
                    "target_claim": "n^3 - n is divisible by 6 for every integer n",
                    "requested_output": "proof",
                    "recommended_tools": [
                        "brute_force",
                        "counterexample_search",
                        "symbolic",
                    ],
                    "ambiguities": [],
                }
            ],
            "StrategyProposalBatch": [
                {
                    "strategies": [
                        {
                            "name": "Test then prove",
                            "description": "Use deterministic tools.",
                            "tools": ["brute_force", "symbolic"],
                        }
                    ]
                }
            ],
            "HypothesisProposalBatch": [
                _three_hypotheses(),
                {
                    "hypotheses": [
                        {
                            "claim": "n^3 - n is divisible by 6 for every integer n",
                            "assumptions": ["n is an integer"],
                            "expected_consequences": ["all residues vanish"],
                            "proposed_proof_route": "repair with residue classes",
                            "tests_to_run": [
                                "counterexample_search",
                                "symbolic_factorization",
                            ],
                        }
                    ]
                },
            ],
        }
    )
    agent = MathResearchAgent(
        AgentConfig(
            llm_enabled=True,
            iterative_refinement_enabled=True,
            max_iterations=2,
        ),
        llm_provider=provider,
    )

    report = agent.run("Prove that n^3 - n is divisible by 6 for every integer n.")
    state = agent.last_state

    assert state is not None
    assert len(state.iteration_records) == 2
    assert state.run_metrics.stop_reason == RunStopReason.NO_BLOCKING_ISSUES
    assert state.run_metrics.llm_calls == 4
    assert report.run_metrics.iterations_completed == 2
    assert any(event["event_type"] == "hypotheses_revised" for event in state.event_log)
    assert state.hypotheses[-1].metadata["revision_iteration"] == 1


def test_experiment_budget_is_hard_capped() -> None:
    agent = MathResearchAgent(AgentConfig(max_experiments=1))

    agent.run("Prove that n^3 - n is divisible by 6 for every integer n.")

    assert agent.last_state is not None
    assert len(agent.last_state.experiment_results) == 1
    assert agent.last_state.run_metrics.experiments_run == 1


def test_duplicate_claims_are_merged_while_routes_and_tests_are_preserved() -> None:
    provider = QueueProvider({
        "HypothesisProposalBatch": [{
            "hypotheses": [
                {
                    "claim": "For all integers n, n^3 - n is divisible by 6.",
                    "proposed_proof_route": "factor",
                    "tests_to_run": ["symbolic_factorization"],
                },
                {
                    "claim": "n^3 - n is divisible by 6 for every integer n",
                    "proposed_proof_route": "residues",
                    "tests_to_run": ["bounded_integer_testing"],
                },
                {
                    "claim": "6 divides n^3 - n for all integers n",
                    "proposed_proof_route": "counterexample first",
                    "tests_to_run": ["counterexample_search"],
                },
            ]
        }],
    })
    problem = ProblemSpec(
        original_text="problem",
        domain=MathDomain.NUMBER_THEORY,
        target_claim="n^3 - n is divisible by 6 for every integer n",
    )
    hypotheses = HypothesisEngine(provider, llm_enabled=True).generate(problem)
    assert len(hypotheses) == 1
    assert set(hypotheses[0].tests_to_run) == {
        "symbolic_factorization",
        "bounded_integer_testing",
        "counterexample_search",
    }
    assert hypotheses[0].metadata["alternative_proof_routes"] == [
        "residues",
        "counterexample first",
    ]
