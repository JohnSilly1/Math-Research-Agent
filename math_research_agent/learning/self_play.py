from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from math_research_agent.learning.guidance import GuidedEnvironment
from math_research_agent.learning.linear_models import (
    LinearPolicyModel,
    LinearValueModel,
    TrainingMetrics,
)
from math_research_agent.learning.traces import ProofTransition, transitions_from_rows
from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.protocols import ProofSearchEnvironment


@dataclass(frozen=True, slots=True)
class SelfPlayTask:
    id: str
    environment_factory: Callable[[], ProofSearchEnvironment]


@dataclass(slots=True)
class SelfPlayRoundResult:
    round_index: int
    episode_count: int
    resolved_count: int
    transition_count: int
    transitions: list[ProofTransition]
    value_metrics: TrainingMetrics | None = None
    policy_metrics: TrainingMetrics | None = None


class SelfPlayLoop:
    """Bounded search → trace → train loop for small policy/value models.

    This is deliberately environment-agnostic. A task factory must provide a verified
    transition system; the loop never uses LLM text as an unverified state transition.
    """

    def __init__(
        self,
        *,
        policy: LinearPolicyModel,
        value: LinearValueModel,
        search_limits: SearchLimits | None = None,
        heuristic_blend: float = 0.25,
    ) -> None:
        self.policy = policy
        self.value = value
        self.search_limits = search_limits or SearchLimits()
        self.heuristic_blend = heuristic_blend

    def run(
        self,
        tasks: Iterable[SelfPlayTask],
        *,
        rounds: int = 1,
        train_epochs: int = 10,
        discount: float = 0.99,
    ) -> list[SelfPlayRoundResult]:
        task_list = list(tasks)
        if not task_list:
            raise ValueError("At least one self-play task is required.")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        results: list[SelfPlayRoundResult] = []
        for round_index in range(rounds):
            rows: list[dict[str, object]] = []
            resolved = 0
            for task in task_list:
                environment = GuidedEnvironment(
                    task.environment_factory(),
                    policy=self.policy,
                    value=self.value,
                    heuristic_blend=self.heuristic_blend,
                )
                search = ProofMCTS(environment, self.search_limits).search()
                if search.outcome in {SearchOutcome.PROVED, SearchOutcome.REFUTED}:
                    resolved += 1
                rows.extend(self._rows(task.id, search))
            transitions = transitions_from_rows(rows, discount=discount)
            value_metrics = None
            policy_metrics = None
            if transitions:
                value_metrics = self.value.train(transitions, epochs=train_epochs, seed=round_index)
                policy_metrics = self.policy.train(
                    transitions,
                    epochs=train_epochs,
                    seed=round_index,
                )
            results.append(
                SelfPlayRoundResult(
                    round_index=round_index,
                    episode_count=len(task_list),
                    resolved_count=resolved,
                    transition_count=len(transitions),
                    transitions=transitions,
                    value_metrics=value_metrics,
                    policy_metrics=policy_metrics,
                )
            )
        return results

    @staticmethod
    def _rows(task_id: str, search: SearchResult) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        path = search.best_path
        for index, edge in enumerate(path):
            terminal = index == len(path) - 1 and search.outcome in {
                SearchOutcome.PROVED,
                SearchOutcome.REFUTED,
            }
            rows.append(
                {
                    "episode_id": task_id,
                    "index": index,
                    "state": search.dag.nodes[edge.source_id].state.description,
                    "action": edge.action.key,
                    "legal_actions": [
                        search.dag.edges[edge_id].action.key
                        for edge_id in search.dag.nodes[edge.source_id].outgoing_edge_ids
                    ],
                    "next_state": search.dag.nodes[edge.target_id].state.description,
                    "reward": 1.0 if terminal else 0.0,
                    "terminal": terminal,
                    "verified": edge.verified,
                    "outcome": edge.outcome.value,
                }
            )
        return rows
