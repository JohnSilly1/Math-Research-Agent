from __future__ import annotations

import hashlib
from collections import deque

from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofEdge,
    ProofNode,
    ProofState,
    SearchOutcome,
    TransitionResult,
)


class ProofDAG:
    """A transposition-aware directed graph with edge-local MCTS statistics.

    Tactics live on edges rather than nodes. This matters because one canonical state may
    be reached from multiple parents through different actions. Backpropagation is done
    along the selected path by ``ProofMCTS``; it must never recursively visit every parent.
    """

    def __init__(self, root_state: ProofState) -> None:
        self.nodes: dict[str, ProofNode] = {}
        self.edges: dict[str, ProofEdge] = {}
        self._node_id_by_state_key: dict[str, str] = {}
        self._edge_id_by_source_action: dict[tuple[str, str], str] = {}
        self.root_id, _ = self.get_or_create_node(root_state)

    def get_or_create_node(self, state: ProofState) -> tuple[str, bool]:
        existing = self._node_id_by_state_key.get(state.key)
        if existing is not None:
            return existing, False
        node_id = f"N-{hashlib.sha256(state.key.encode('utf-8')).hexdigest()[:16]}"
        # A cryptographic-prefix collision is extraordinarily unlikely, but deterministic
        # collision handling keeps the structure correct under adversarial state keys.
        if node_id in self.nodes and self.nodes[node_id].state.key != state.key:
            suffix = 1
            base = node_id
            while f"{base}-{suffix}" in self.nodes:
                suffix += 1
            node_id = f"{base}-{suffix}"
        self.nodes[node_id] = ProofNode(id=node_id, state=state)
        self._node_id_by_state_key[state.key] = node_id
        return node_id, True

    def add_transition(
        self,
        source_id: str,
        action: ActionProposal,
        transition: TransitionResult,
        *,
        normalized_prior: float,
    ) -> tuple[str, bool]:
        if source_id not in self.nodes:
            raise KeyError(f"Unknown source node {source_id!r}.")
        edge_key = (source_id, action.key)
        existing_edge_id = self._edge_id_by_source_action.get(edge_key)
        if existing_edge_id is not None:
            return existing_edge_id, False

        target_id, created_node = self.get_or_create_node(transition.state)
        digest_input = f"{source_id}\0{action.key}\0{target_id}".encode("utf-8")
        edge_id = f"E-{hashlib.sha256(digest_input).hexdigest()[:16]}"
        if edge_id in self.edges:
            suffix = 1
            base = edge_id
            while f"{base}-{suffix}" in self.edges:
                suffix += 1
            edge_id = f"{base}-{suffix}"

        edge = ProofEdge(
            id=edge_id,
            source_id=source_id,
            target_id=target_id,
            action=action,
            prior=normalized_prior,
            outcome=transition.outcome,
            verified=transition.verified,
            reason=transition.reason,
            certificate=dict(transition.certificate),
        )
        self.edges[edge_id] = edge
        self._edge_id_by_source_action[edge_key] = edge_id
        self.nodes[source_id].outgoing_edge_ids.append(edge_id)
        self.nodes[target_id].incoming_edge_ids.add(edge_id)

        target = self.nodes[target_id]
        if transition.outcome in {
            SearchOutcome.PROVED,
            SearchOutcome.REFUTED,
            SearchOutcome.DEAD_END,
            SearchOutcome.ERROR,
        }:
            target.terminal_outcome = transition.outcome
            target.terminal_reward = max(-1.0, min(1.0, transition.reward))
        return edge_id, created_node

    def mark_expanded(self, node_id: str, *, value_estimate: float) -> None:
        node = self.nodes[node_id]
        node.expanded = True
        node.value_estimate = max(-1.0, min(1.0, value_estimate))

    def mark_expansion_error(self, node_id: str, error: str) -> None:
        node = self.nodes[node_id]
        node.expanded = True
        node.expansion_error = error
        node.terminal_outcome = SearchOutcome.ERROR
        node.terminal_reward = -1.0


    def mark_dead(
        self,
        node_id: str,
        *,
        reason: str,
        reward: float = -1.0,
        certificate: dict[str, object] | None = None,
    ) -> None:
        """Invalidate one canonical state without recursively walking all parents."""
        node = self.nodes[node_id]
        node.terminal_outcome = SearchOutcome.DEAD_END
        node.terminal_reward = max(-1.0, min(0.0, reward))
        node.invalidation_reason = reason
        node.invalidation_certificate = dict(certificate or {})
        for edge_id in node.incoming_edge_ids:
            edge = self.edges[edge_id]
            edge.outcome = SearchOutcome.DEAD_END
            edge.reason = reason
            if certificate:
                edge.certificate.update(certificate)

    def kill_by_lemma(
        self,
        lemma_key: str,
        *,
        reason: str,
        certificate: dict[str, object] | None = None,
    ) -> list[str]:
        """Mark every state depending on a refuted lemma as a dead end.

        Dependency information is environment-owned and carried in
        ``ProofState.metadata['depends_on_lemmas']``. The DAG does not infer semantic
        dependencies from display text.
        """
        killed: list[str] = []
        for node_id, node in self.nodes.items():
            dependencies = {str(value) for value in node.state.metadata.get("depends_on_lemmas", [])}
            if lemma_key not in dependencies and node.state.metadata.get("lemma_key") != lemma_key:
                continue
            if node.terminal_outcome == SearchOutcome.DEAD_END:
                continue
            self.mark_dead(
                node_id,
                reason=reason,
                certificate=certificate,
            )
            killed.append(node_id)
        return killed

    def selected_path_nodes(self, edge_ids: list[str]) -> list[str]:
        nodes = [self.root_id]
        for edge_id in edge_ids:
            nodes.append(self.edges[edge_id].target_id)
        return nodes

    def best_path(self, *, resolved_only: bool = False) -> list[ProofEdge]:
        """Return a high-value simple path from root.

        The path never revisits a node. When ``resolved_only`` is true, breadth-first
        search first finds a terminal proved/refuted node and reconstructs its path.
        """

        if resolved_only:
            resolved = self._shortest_resolved_path()
            if resolved is not None:
                return [self.edges[edge_id] for edge_id in resolved]

        path: list[ProofEdge] = []
        visited = {self.root_id}
        node_id = self.root_id
        while True:
            candidates = [
                self.edges[edge_id]
                for edge_id in self.nodes[node_id].outgoing_edge_ids
                if self.edges[edge_id].target_id not in visited
                and self.edges[edge_id].outcome != SearchOutcome.DEAD_END
            ]
            if not candidates:
                break
            edge = max(
                candidates,
                key=lambda item: (item.visit_count, item.q_value, item.prior, item.id),
            )
            path.append(edge)
            node_id = edge.target_id
            visited.add(node_id)
            if self.nodes[node_id].terminal:
                break
        return path

    def _shortest_resolved_path(self) -> list[str] | None:
        queue: deque[tuple[str, list[str]]] = deque([(self.root_id, [])])
        visited = {self.root_id}
        while queue:
            node_id, path = queue.popleft()
            node = self.nodes[node_id]
            if node.terminal_outcome in {SearchOutcome.PROVED, SearchOutcome.REFUTED}:
                return path
            for edge_id in node.outgoing_edge_ids:
                edge = self.edges[edge_id]
                if edge.target_id in visited:
                    continue
                visited.add(edge.target_id)
                queue.append((edge.target_id, [*path, edge_id]))
        return None
