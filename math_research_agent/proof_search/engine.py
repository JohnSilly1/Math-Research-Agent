from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from math_research_agent.proof_search.dag import ProofDAG
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofEdge,
    ProofState,
    SearchLimits,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.proof_search.protocols import ProofSearchEnvironment


@dataclass(slots=True)
class SearchResult:
    outcome: SearchOutcome
    dag: ProofDAG
    iterations: int
    elapsed_ms: float
    selected_edge_ids: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def best_path(self) -> list[ProofEdge]:
        return [self.dag.edges[edge_id] for edge_id in self.selected_edge_ids]


@dataclass(frozen=True, slots=True)
class SearchStep:
    """Observable result of exactly one MCTS iteration.

    ``new_edge_ids`` is the exchange boundary used by dual search. A coordinator can
    inspect newly created verified certificates without reaching into environment internals.
    """

    iteration: int
    selected_edge_ids: tuple[str, ...]
    leaf_id: str
    new_edge_ids: tuple[str, ...]
    backed_up_value: float
    terminal_node_id: str | None = None


class ProofSearchSession:
    """Stateful, interruptible PUCT session.

    v0.8 exposed only an all-at-once ``search`` call. Dual proof/refutation search needs
    bounded alternation, so v0.9 makes one verified MCTS iteration an explicit operation.
    The session owns one DAG and preserves all statistics between calls to ``step``.
    """

    def __init__(
        self,
        environment: ProofSearchEnvironment,
        limits: SearchLimits | None = None,
    ) -> None:
        self.environment = environment
        self.limits = limits or SearchLimits()
        self.dag = ProofDAG(self.environment.initial_state())
        self.completed_iterations = 0
        self.started = time.perf_counter()
        self._rng = random.Random(self.limits.random_seed)
        self._finished: SearchResult | None = None
        self._budget_reason = ""

    @property
    def finished(self) -> bool:
        return self._finished is not None

    @property
    def result(self) -> SearchResult | None:
        return self._finished

    @property
    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.started

    def step(self) -> SearchStep | None:
        """Execute one iteration or finalize when a hard limit has been reached."""
        if self._finished is not None:
            return None
        if self.elapsed_seconds >= self.limits.timeout_seconds:
            self._finish(
                SearchOutcome.TIMEOUT,
                "Proof search exceeded its wall-clock timeout.",
            )
            return None
        if self.completed_iterations >= self.limits.max_iterations:
            self._finish(
                SearchOutcome.BUDGET_EXHAUSTED,
                "Proof search exhausted its iteration budget without resolution.",
            )
            return None
        if len(self.dag.nodes) >= self.limits.max_nodes or len(self.dag.edges) >= self.limits.max_edges:
            self._finish(
                SearchOutcome.BUDGET_EXHAUSTED,
                "Proof search reached its graph-size budget.",
            )
            return None

        path, leaf_id, cycle_blocked = self._select()
        leaf = self.dag.nodes[leaf_id]
        terminal_node_id: str | None = None
        new_edge_ids: list[str] = []

        if leaf.terminal:
            value = leaf.terminal_reward
            terminal_node_id = leaf_id
        elif cycle_blocked:
            value = -0.25
        elif leaf.state.depth >= self.limits.max_depth:
            value = -0.10
        elif not leaf.expanded:
            value, terminal_node_id, new_edge_ids = self._expand(leaf_id)
        else:
            value = -0.50

        self._backpropagate(path, value)
        self.completed_iterations += 1

        step = SearchStep(
            iteration=self.completed_iterations - 1,
            selected_edge_ids=tuple(path),
            leaf_id=leaf_id,
            new_edge_ids=tuple(new_edge_ids),
            backed_up_value=value,
            terminal_node_id=terminal_node_id,
        )

        if terminal_node_id is not None:
            terminal = self.dag.nodes[terminal_node_id]
            if terminal.terminal_outcome in {SearchOutcome.PROVED, SearchOutcome.REFUTED}:
                self._finish(
                    terminal.terminal_outcome,
                    "A deterministically verified terminal state was reached.",
                    resolved=True,
                )
        return step

    def run(self) -> SearchResult:
        while self._finished is None:
            self.step()
        return self._finished

    def stop(self, outcome: SearchOutcome, reason: str, *, resolved: bool = False) -> SearchResult:
        """Finalize from an external coordinator such as DualProofSearch."""
        if self._finished is None:
            self._finish(outcome, reason, resolved=resolved)
        return self._finished

    def _finish(self, outcome: SearchOutcome, reason: str, *, resolved: bool = False) -> None:
        path = self.dag.best_path(resolved_only=resolved)
        self._finished = SearchResult(
            outcome=outcome,
            dag=self.dag,
            iterations=self.completed_iterations,
            elapsed_ms=round(self.elapsed_seconds * 1000, 3),
            selected_edge_ids=[edge.id for edge in path],
            reason=reason,
        )

    def _select(self) -> tuple[list[str], str, bool]:
        node_id = self.dag.root_id
        path: list[str] = []
        visited = {node_id}

        while True:
            node = self.dag.nodes[node_id]
            if node.terminal or not node.expanded:
                return path, node_id, False

            candidates = [
                self.dag.edges[edge_id]
                for edge_id in node.outgoing_edge_ids
                if self.dag.edges[edge_id].outcome != SearchOutcome.DEAD_END
                and self.dag.edges[edge_id].target_id not in visited
                and not self.dag.nodes[self.dag.edges[edge_id].target_id].terminal_outcome
                == SearchOutcome.DEAD_END
            ]
            if not candidates:
                return path, node_id, True

            parent_visits = 1 + sum(edge.visit_count for edge in candidates)
            scores: list[tuple[float, float, ProofEdge]] = []
            for edge in candidates:
                exploration = (
                    self.limits.c_puct
                    * edge.prior
                    * math.sqrt(parent_visits)
                    / (1 + edge.visit_count)
                )
                score = edge.q_value - edge.virtual_loss + exploration
                scores.append((score, self._rng.random(), edge))
            _, _, selected = max(scores, key=lambda item: (item[0], item[1]))
            path.append(selected.id)
            node_id = selected.target_id
            visited.add(node_id)

    def _expand(self, node_id: str) -> tuple[float, str | None, list[str]]:
        node = self.dag.nodes[node_id]
        try:
            proposals = list(self.environment.legal_actions(node.state))
        except Exception as exc:
            self.dag.mark_expansion_error(
                node_id,
                f"legal_actions failed: {type(exc).__name__}: {exc}",
            )
            return -1.0, node_id, []

        deduplicated: dict[str, ActionProposal] = {}
        for proposal in proposals:
            if not proposal.key or proposal.key in deduplicated:
                continue
            deduplicated[proposal.key] = proposal
        actions = list(deduplicated.values())[: self.limits.max_actions_per_node]
        if not actions:
            self.dag.mark_dead(
                node_id,
                reason="No legal actions are available.",
                reward=-0.5,
            )
            self.dag.mark_expanded(node_id, value_estimate=-0.5)
            return -0.5, node_id, []

        positive_priors = [max(0.0, action.prior) for action in actions]
        prior_total = sum(positive_priors)
        if prior_total <= 0:
            normalized = [1.0 / len(actions)] * len(actions)
        else:
            normalized = [prior / prior_total for prior in positive_priors]

        terminal_node_id: str | None = None
        new_edge_ids: list[str] = []
        for action, prior in zip(actions, normalized, strict=True):
            if len(self.dag.nodes) >= self.limits.max_nodes or len(self.dag.edges) >= self.limits.max_edges:
                break
            try:
                transition = self.environment.transition(node.state, action)
            except Exception as exc:
                transition = TransitionResult(
                    state=ProofState(
                        key=f"error:{node.state.key}:{action.key}",
                        description=f"Transition error for {action.label}",
                        depth=node.state.depth + 1,
                        metadata={"error": f"{type(exc).__name__}: {exc}"},
                    ),
                    outcome=SearchOutcome.ERROR,
                    reward=-1.0,
                    verified=False,
                    reason=f"transition failed: {type(exc).__name__}: {exc}",
                )
            edge_id, created = self.dag.add_transition(
                node_id,
                action,
                transition,
                normalized_prior=prior,
            )
            if created or edge_id not in new_edge_ids:
                new_edge_ids.append(edge_id)
            if transition.outcome in {SearchOutcome.PROVED, SearchOutcome.REFUTED}:
                # Keep the first deterministic resolution from this expansion. The edge is
                # still stored even when another action also resolves the state.
                terminal_node_id = terminal_node_id or self.dag.edges[edge_id].target_id

        try:
            value = max(-1.0, min(1.0, float(self.environment.evaluate(node.state))))
        except Exception as exc:
            self.dag.mark_expansion_error(
                node_id,
                f"evaluate failed: {type(exc).__name__}: {exc}",
            )
            return -1.0, node_id, new_edge_ids
        self.dag.mark_expanded(node_id, value_estimate=value)
        return value, terminal_node_id, new_edge_ids

    def _backpropagate(self, path: list[str], value: float) -> None:
        discounted = max(-1.0, min(1.0, value))
        for edge_id in reversed(path):
            edge = self.dag.edges[edge_id]
            edge.visit_count += 1
            edge.value_sum += discounted
            discounted *= self.limits.discount


class ProofMCTS:
    """Compatibility facade for an all-at-once PUCT search."""

    def __init__(
        self,
        environment: ProofSearchEnvironment,
        limits: SearchLimits | None = None,
    ) -> None:
        self.environment = environment
        self.limits = limits or SearchLimits()

    def search(self) -> SearchResult:
        return ProofSearchSession(self.environment, self.limits).run()
