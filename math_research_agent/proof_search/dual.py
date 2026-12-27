from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from math_research_agent.proof_search.engine import ProofSearchSession, SearchResult, SearchStep
from math_research_agent.proof_search.knowledge import (
    CounterexampleCertificate,
    NecessaryCondition,
    SharedProofKnowledge,
)
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.protocols import ProofSearchEnvironment


class DualOutcome(StrEnum):
    PROVED = "proved"
    REFUTED = "refuted"
    UNRESOLVED = "unresolved"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class DualSearchLimits:
    max_total_iterations: int = 256
    timeout_seconds: float = 20.0
    proof_iterations_per_turn: int = 1
    refutation_iterations_per_turn: int = 1

    def __post_init__(self) -> None:
        if self.max_total_iterations < 1:
            raise ValueError("max_total_iterations must be >= 1")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if self.proof_iterations_per_turn < 1 or self.refutation_iterations_per_turn < 1:
            raise ValueError("iterations per turn must be >= 1")


@dataclass(slots=True)
class DualSearchResult:
    outcome: DualOutcome
    proof_result: SearchResult
    refutation_result: SearchResult
    shared_knowledge: SharedProofKnowledge
    total_iterations: int
    elapsed_ms: float
    killed_proof_nodes: list[str] = field(default_factory=list)
    exchange_events: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""


class DualProofSearch:
    """Alternating proof and refutation PUCT with certificate exchange.

    This is CEGIS-like coordination, not two LLMs arguing. Only verified edge
    certificates enter ``SharedProofKnowledge``. A counterexample to a lemma invalidates
    proof states that explicitly declare that dependency in state metadata.
    """

    def __init__(
        self,
        proof_environment: ProofSearchEnvironment,
        refutation_environment: ProofSearchEnvironment,
        *,
        search_limits: SearchLimits | None = None,
        dual_limits: DualSearchLimits | None = None,
        shared_knowledge: SharedProofKnowledge | None = None,
    ) -> None:
        base = search_limits or SearchLimits()
        self.dual_limits = dual_limits or DualSearchLimits(
            max_total_iterations=max(2, base.max_iterations * 2),
            timeout_seconds=max(base.timeout_seconds, 1.0) * 2,
        )
        # Each side may use the whole total budget if the other side resolves early, while
        # the coordinator still enforces the global cap.
        side_limits = SearchLimits(
            max_iterations=self.dual_limits.max_total_iterations,
            max_nodes=base.max_nodes,
            max_edges=base.max_edges,
            max_depth=base.max_depth,
            timeout_seconds=self.dual_limits.timeout_seconds,
            max_actions_per_node=base.max_actions_per_node,
            c_puct=base.c_puct,
            discount=base.discount,
            random_seed=base.random_seed,
        )
        ref_limits = SearchLimits(
            max_iterations=side_limits.max_iterations,
            max_nodes=side_limits.max_nodes,
            max_edges=side_limits.max_edges,
            max_depth=side_limits.max_depth,
            timeout_seconds=side_limits.timeout_seconds,
            max_actions_per_node=side_limits.max_actions_per_node,
            c_puct=side_limits.c_puct,
            discount=side_limits.discount,
            random_seed=base.random_seed + 1,
        )
        self.proof = ProofSearchSession(proof_environment, side_limits)
        self.refutation = ProofSearchSession(refutation_environment, ref_limits)
        self.shared = shared_knowledge or SharedProofKnowledge()
        self._killed: list[str] = []
        self._exchange_events: list[dict[str, Any]] = []

    def search(self) -> DualSearchResult:
        started = time.perf_counter()
        total_iterations = 0
        outcome = DualOutcome.UNRESOLVED
        reason = "Both searches exhausted their budgets without a verified resolution."

        while total_iterations < self.dual_limits.max_total_iterations:
            if time.perf_counter() - started >= self.dual_limits.timeout_seconds:
                outcome = DualOutcome.TIMEOUT
                reason = "Dual proof/refutation search exceeded its global timeout."
                break

            progressed = False
            for _ in range(self.dual_limits.proof_iterations_per_turn):
                step = self.proof.step()
                if step is None:
                    break
                progressed = True
                total_iterations += 1
                self._exchange("proof", self.proof, step)
                if total_iterations >= self.dual_limits.max_total_iterations:
                    break

            # Complete the alternating round before adjudicating. This guarantees that a
            # refutation search receives search time even when the proof side resolves in
            # its first expansion, and makes inconsistent certificates detectable.
            for _ in range(self.dual_limits.refutation_iterations_per_turn):
                if total_iterations >= self.dual_limits.max_total_iterations:
                    break
                step = self.refutation.step()
                if step is None:
                    break
                progressed = True
                total_iterations += 1
                self._exchange("refutation", self.refutation, step)

            proof_outcome = self.proof.result.outcome if self.proof.result is not None else None
            refutation_outcome = (
                self.refutation.result.outcome if self.refutation.result is not None else None
            )
            proof_refuted = proof_outcome == SearchOutcome.REFUTED
            proof_proved = proof_outcome == SearchOutcome.PROVED
            refutation_found = (
                refutation_outcome == SearchOutcome.REFUTED
                and self._result_targets_original(self.refutation.result)
            )

            if proof_proved and refutation_found:
                outcome = DualOutcome.ERROR
                reason = (
                    "Deterministic proof and refutation certificates conflict; the run is "
                    "quarantined instead of choosing a verdict."
                )
                break
            if proof_refuted or refutation_found:
                outcome = DualOutcome.REFUTED
                reason = (
                    "The proof environment itself found a validated counterexample."
                    if proof_refuted
                    else "The refutation tree found a validated counterexample."
                )
                break
            if proof_proved:
                outcome = DualOutcome.PROVED
                reason = "The proof tree reached a deterministically verified proof."
                break
            if not progressed or (self.proof.finished and self.refutation.finished):
                break

        proof_result = self.proof.result or self.proof.stop(
            SearchOutcome.BUDGET_EXHAUSTED,
            "Stopped by the dual-search coordinator.",
        )
        refutation_result = self.refutation.result or self.refutation.stop(
            SearchOutcome.BUDGET_EXHAUSTED,
            "Stopped by the dual-search coordinator.",
        )
        return DualSearchResult(
            outcome=outcome,
            proof_result=proof_result,
            refutation_result=refutation_result,
            shared_knowledge=self.shared,
            total_iterations=total_iterations,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            killed_proof_nodes=list(dict.fromkeys(self._killed)),
            exchange_events=list(self._exchange_events),
            reason=reason,
        )

    @staticmethod
    def _result_targets_original(result: SearchResult | None) -> bool:
        if result is None or not result.best_path:
            return True
        certificate = result.best_path[-1].certificate
        return str(certificate.get("target_kind", "claim")) != "lemma"

    def _exchange(
        self,
        side: str,
        session: ProofSearchSession,
        step: SearchStep,
    ) -> None:
        for edge_id in step.new_edge_ids:
            edge = session.dag.edges[edge_id]
            if not edge.verified:
                continue
            certificate = edge.certificate
            certificate_type = str(certificate.get("certificate_type", ""))
            if certificate_type in {"counterexample_to_lemma", "counterexample_to_claim"}:
                target_kind = str(certificate.get("target_kind", "claim"))
                target_key = str(certificate.get("target_key", ""))
                assignment = certificate.get("assignment", {})
                witness = certificate.get("counterexample", {})
                if not target_key or not isinstance(assignment, dict) or not isinstance(witness, dict):
                    continue
                counterexample = CounterexampleCertificate(
                    target_key=target_key,
                    target_kind=target_kind,
                    assignment=assignment,
                    witness=witness,
                    verifier=str(certificate.get("verifier", "deterministic_environment")),
                    reason=edge.reason,
                )
                published = self.shared.publish_counterexample(counterexample)
                killed: list[str] = []
                if published and target_kind == "lemma":
                    killed = self.proof.dag.kill_by_lemma(
                        target_key,
                        reason=f"Shared refutation certificate invalidated lemma {target_key}.",
                        certificate={"counterexample": witness},
                    )
                    self._killed.extend(killed)
                self._exchange_events.append(
                    {
                        "side": side,
                        "event": "counterexample_exchange",
                        "target_key": target_key,
                        "target_kind": target_kind,
                        "published": published,
                        "killed_proof_nodes": killed,
                    }
                )
            elif certificate_type in {"necessary_condition", "necessary_conditions"}:
                raw_conditions: list[dict[str, Any]]
                if certificate_type == "necessary_condition":
                    raw_conditions = [dict(certificate)]
                else:
                    raw = certificate.get("conditions", [])
                    if not isinstance(raw, list):
                        continue
                    raw_conditions = [dict(item) for item in raw if isinstance(item, dict)]

                published_any = False
                for condition_certificate in raw_conditions:
                    key = str(condition_certificate.get("condition_key", ""))
                    statement = str(condition_certificate.get("statement", ""))
                    if not key or not statement:
                        continue
                    merged_certificate = {
                        **condition_certificate,
                        "certificate_type": "necessary_condition",
                        "parent_method": certificate.get("method"),
                    }
                    published = self.shared.publish_necessary_condition(
                        NecessaryCondition(
                            key=key,
                            statement=statement,
                            source_state_key=session.dag.nodes[edge.source_id].state.key,
                            certificate=merged_certificate,
                        )
                    )
                    published_any = published_any or published
                    self._exchange_events.append(
                        {
                            "side": side,
                            "event": "necessary_condition_exchange",
                            "condition_key": key,
                            "published": published,
                        }
                    )

                # Environments may use the new verified knowledge only to reorder legal
                # actions. They never receive permission to manufacture a verdict from it.
                if published_any:
                    opposite_environment = (
                        self.refutation.environment if side == "proof" else self.proof.environment
                    )
                    update = getattr(opposite_environment, "update_knowledge", None)
                    if callable(update):
                        update(self.shared)
