from __future__ import annotations

from math_research_agent.core.schemas import (
    FailurePatternMatch,
    MathDomain,
    ProblemSpec,
    Strategy,
    StrategyMemoryMatch,
)
from math_research_agent.llm.prompts import strategy_selection_prompt
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.schemas import StrategyProposalBatch
from math_research_agent.llm.sync import run_sync


class StrategySelector:
    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        *,
        llm_enabled: bool = False,
    ) -> None:
        self.llm_provider = llm_provider
        self.llm_enabled = llm_enabled
        self.llm_calls = 0
        self.last_llm_error: str | None = None

    def select(
        self,
        problem: ProblemSpec,
        memory_matches: list[StrategyMemoryMatch] | None = None,
        failure_matches: list[FailurePatternMatch] | None = None,
    ) -> list[Strategy]:
        if self.llm_enabled and self.llm_provider is not None:
            self.llm_calls += 1
            try:
                batch = run_sync(
                    self.llm_provider.complete_json(
                        strategy_selection_prompt(problem, memory_matches, failure_matches),
                        StrategyProposalBatch,
                    )
                )
                strategies = [
                    Strategy(
                        id=f"S{index}",
                        name=proposal.name,
                        description=proposal.description,
                        domain=problem.domain,
                        tools=proposal.tools,
                    )
                    for index, proposal in enumerate(batch.strategies, start=1)
                ]
                return self._append_memory_strategies(strategies, problem, memory_matches or [])
            except Exception as exc:
                self.last_llm_error = str(exc)
        return self._append_memory_strategies(
            self._select_rule_based(problem), problem, memory_matches or []
        )

    def _append_memory_strategies(
        self,
        strategies: list[Strategy],
        problem: ProblemSpec,
        memory_matches: list[StrategyMemoryMatch],
    ) -> list[Strategy]:
        result = list(strategies)
        fingerprints = {
            (strategy.name.lower(), tuple(sorted(strategy.tools))) for strategy in result
        }
        for match in memory_matches:
            record = match.record
            fingerprint = (record.strategy_name.lower(), tuple(sorted(record.tools)))
            if fingerprint in fingerprints:
                continue
            result.append(
                Strategy(
                    id=f"S{len(result) + 1}",
                    name=f"Memory candidate: {record.strategy_name}",
                    description=(
                        f"Retrieved prior tactic (similarity={match.similarity:.3f}); "
                        "it must be re-verified for the current problem."
                    ),
                    domain=problem.domain,
                    tools=record.tools,
                    metadata={
                        "source": "strategy_memory",
                        "memory_id": record.id,
                        "similarity": match.similarity,
                        "memory_is_evidence": False,
                    },
                )
            )
            fingerprints.add(fingerprint)
        return result

    def _select_rule_based(self, problem: ProblemSpec) -> list[Strategy]:
        if problem.domain == MathDomain.NUMBER_THEORY:
            strategies = [
                Strategy(
                    id="S1",
                    name="Test small integer cases",
                    description="Evaluate the claim on a bounded range of integers.",
                    domain=problem.domain,
                    tools=["brute_force"],
                ),
                Strategy(
                    id="S2",
                    name="Factor expression",
                    description="Use symbolic factorization to expose divisibility structure.",
                    domain=problem.domain,
                    tools=["symbolic"],
                ),
                Strategy(
                    id="S3",
                    name="Use modular arithmetic",
                    description="Look for residue-class reasoning that covers all integers.",
                    domain=problem.domain,
                    tools=["symbolic"],
                ),
                Strategy(
                    id="S4",
                    name="Search for counterexamples",
                    description="Try to refute the universal claim in a bounded integer range.",
                    domain=problem.domain,
                    tools=["counterexample_search"],
                ),
                Strategy(
                    id="S5",
                    name="Attempt symbolic proof",
                    description="Promote only tool-supported symbolic evidence, not samples.",
                    domain=problem.domain,
                    tools=["symbolic", "verifier"],
                ),
            ]
            if "brute_force" not in problem.recommended_tools:
                strategies = [
                    strategy for strategy in strategies if "brute_force" not in strategy.tools
                ]
            if "symbolic" not in problem.recommended_tools:
                strategies = [
                    strategy for strategy in strategies if "symbolic" not in strategy.tools
                ]
            if "formal_proof" in problem.recommended_tools:
                strategies.append(
                    Strategy(
                        id=f"S{len(strategies) + 1}",
                        name="Attempt Lean proof synthesis",
                        description=(
                            "Generate a Lean proof candidate and accept it only after Lean checks "
                            "the assembled theorem."
                        ),
                        domain=problem.domain,
                        tools=["formal_proof"],
                    )
                )
            return strategies

        if problem.domain == MathDomain.ALGEBRA:
            return [
                Strategy(
                    id="S1",
                    name="Solve equation symbolically",
                    description="Use SymPy to solve a simple univariate polynomial equation.",
                    domain=problem.domain,
                    tools=["algebra_solve"],
                )
            ]

        if problem.domain == MathDomain.INEQUALITY:
            strategies = [
                Strategy(
                    id="S1",
                    name="Rewrite as square",
                    description="Move all terms to one side and factor as a square.",
                    domain=problem.domain,
                    tools=["inequality_rewrite"],
                )
            ]
            if "formal_proof" in problem.recommended_tools:
                strategies.append(
                    Strategy(
                        id="S2",
                        name="Attempt Lean proof synthesis",
                        description="Check a generated proof term with Lean 4.",
                        domain=problem.domain,
                        tools=["formal_proof"],
                    )
                )
            return strategies

        return [
            Strategy(
                id="S1",
                name="Run available checks",
                description="Use deterministic tools that match the parsed problem.",
                domain=problem.domain,
                tools=problem.recommended_tools,
            )
        ]
