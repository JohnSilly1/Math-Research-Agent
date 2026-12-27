from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from math_research_agent.core.schemas import VerificationLevel
from math_research_agent.literature.analogy import CrossDomainAnalogyEngine
from math_research_agent.open_problems.forcing import AdversarialForcer
from math_research_agent.open_problems.models import (
    FrontierEdgeKind,
    FrontierNodeRecord,
    FrontierNodeStatus,
    OpenProblemAction,
    OpenProblemActionResult,
    OpenProblemActionType,
    OpenProblemDefinition,
)
from math_research_agent.open_problems.workspace import OpenProblemWorkspace
from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.frontier import FrontierDirection, LemmaFrontierExplorer
from math_research_agent.proof_search.lemmas import AbductiveLemmaGenerator
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.protocols import ProofSearchEnvironment


EnvironmentResolver = Callable[[str], ProofSearchEnvironment | None]


@dataclass(frozen=True, slots=True)
class OpenProblemCycleResult:
    problem_id: str
    actions_considered: int
    actions_executed: int
    results: tuple[OpenProblemActionResult, ...]
    summary: dict[str, Any]


class OpenProblemEnvironment:
    """Research environment over a persistent frontier, not a fake one-shot theorem goal.

    The environment exposes high-level actions but deliberately does not implement the ordinary
    ``ProofSearchEnvironment`` protocol: PUCT expands every legal action at a node, while an open
    research workspace needs explicit scheduling, checkpointing, and external-cost accounting.
    Each selected proof/refutation action may itself run a bounded PUCT search.
    """

    def __init__(
        self,
        *,
        workspace: OpenProblemWorkspace,
        proof_resolver: EnvironmentResolver,
        refutation_resolver: EnvironmentResolver | None = None,
        proof_limits: SearchLimits | None = None,
        refutation_limits: SearchLimits | None = None,
        lemma_generator: AbductiveLemmaGenerator | None = None,
        frontier_explorer: LemmaFrontierExplorer | None = None,
        analogy_engine: CrossDomainAnalogyEngine | None = None,
        forcer: AdversarialForcer | None = None,
        personal_mathlib: PersonalMathlib | None = None,
    ) -> None:
        self.workspace = workspace
        self.proof_resolver = proof_resolver
        self.refutation_resolver = refutation_resolver
        self.proof_limits = proof_limits or SearchLimits(max_iterations=200, timeout_seconds=30.0)
        self.refutation_limits = refutation_limits or SearchLimits(
            max_iterations=100,
            timeout_seconds=15.0,
        )
        self.lemma_generator = lemma_generator
        self.frontier_explorer = frontier_explorer
        self.analogy_engine = analogy_engine
        self.forcer = forcer
        self.personal_mathlib = personal_mathlib

    def initialize(
        self,
        definition: OpenProblemDefinition,
        *,
        frontier_statements: Sequence[str] = (),
    ) -> FrontierNodeRecord:
        self.workspace.add_problem(definition)
        root = self.workspace.add_frontier_node(
            problem_id=definition.id,
            statement=definition.statement,
            rationale="Root statement of the open-problem workspace.",
            priority=1.0,
            source="root",
            metadata={"role": "root", "open_problem_is_not_assumed_true": True},
        )
        for statement in frontier_statements:
            child = self.workspace.add_frontier_node(
                problem_id=definition.id,
                statement=statement,
                rationale="User-supplied initial frontier item; unverified planning context.",
                priority=0.75,
                source="seed",
                metadata={"planning_context_only": True},
            )
            self.workspace.add_edge(
                problem_id=definition.id,
                source_node_id=root.id,
                target_node_id=child.id,
                kind=FrontierEdgeKind.REQUIRES,
                required=False,
                rationale="Candidate research direction, not a certified implication.",
            )
        self.workspace.record_event(
            definition.id,
            "open_problem_initialized",
            {"root_node_id": root.id, "seed_count": len(frontier_statements)},
        )
        return root

    def legal_actions(self, problem_id: str) -> list[OpenProblemAction]:
        actions: list[OpenProblemAction] = []
        nodes = self.workspace.list_nodes(
            problem_id,
            statuses=(FrontierNodeStatus.OPEN, FrontierNodeStatus.SURVIVED, FrontierNodeStatus.PROVED),
        )
        for node in nodes:
            if node.status in {FrontierNodeStatus.OPEN, FrontierNodeStatus.SURVIVED}:
                actions.append(self._action(node, OpenProblemActionType.ATTEMPT_REFUTATION, 0.95))
                actions.append(self._action(node, OpenProblemActionType.ATTEMPT_PROOF, 0.90))
                if self.lemma_generator is not None:
                    actions.append(self._action(node, OpenProblemActionType.INVENT_SUBLEMMA, 0.60))
                if self.analogy_engine is not None:
                    actions.append(self._action(node, OpenProblemActionType.FIND_ANALOGY, 0.35))
            if node.status == FrontierNodeStatus.PROVED:
                if self.frontier_explorer is not None:
                    actions.append(self._action(node, OpenProblemActionType.PUSH_BOUNDARY, 0.55))
                if self.forcer is not None:
                    actions.append(self._action(node, OpenProblemActionType.FORCE_NECESSITY, 0.40))
        return sorted(actions, key=lambda item: (-item.priority, item.id))

    def apply_action(self, action: OpenProblemAction) -> OpenProblemActionResult:
        node = self.workspace.get_node(action.node_id)
        if node is None or node.problem_id != action.problem_id:
            raise ValueError("Action references an unknown frontier node.")
        handlers = {
            OpenProblemActionType.ATTEMPT_PROOF: self._attempt_proof,
            OpenProblemActionType.ATTEMPT_REFUTATION: self._attempt_refutation,
            OpenProblemActionType.INVENT_SUBLEMMA: self._invent_sublemmas,
            OpenProblemActionType.PUSH_BOUNDARY: self._push_boundary,
            OpenProblemActionType.FIND_ANALOGY: self._find_analogies,
            OpenProblemActionType.FORCE_NECESSITY: self._force_necessity,
        }
        result = handlers[action.action_type](action, node)
        self.workspace.record_event(
            action.problem_id,
            "open_problem_action_result",
            result.model_dump(mode="json"),
        )
        return result

    def _attempt_proof(
        self,
        action: OpenProblemAction,
        node: FrontierNodeRecord,
    ) -> OpenProblemActionResult:
        environment = self.proof_resolver(node.statement)
        if environment is None:
            updated = self.workspace.update_node(
                node.id,
                metadata_update={
                    "proof_adapter_unsupported": True,
                    "proof_adapter_note": (
                        "The statement remains on the research frontier; only the current "
                        "deterministic adapter lacks coverage."
                    ),
                },
            )
            return OpenProblemActionResult(
                action=action,
                status=updated.status,
                reason=(
                    "No verified proof-search environment supports this frontier statement. "
                    "The node remains open for lemma invention, analogies, or future adapters."
                ),
                node=updated,
            )
        result = ProofMCTS(environment, self.proof_limits).search()
        certificate = result.best_path[-1].certificate if result.best_path else {}
        if result.outcome == SearchOutcome.PROVED:
            level = _verification_level(certificate)
            updated = self.workspace.update_node(
                node.id,
                status=FrontierNodeStatus.PROVED,
                verification_level=level,
                certificate=certificate,
                metadata_update={"proof_search": _search_metrics(result)},
            )
            if self.personal_mathlib is not None and level == VerificationLevel.SYMBOLIC:
                try:
                    self.personal_mathlib.add_symbolic_lemma(
                        statement=node.statement,
                        certificate=certificate,
                        source_problem=self.workspace.get_problem(node.problem_id).statement,  # type: ignore[union-attr]
                        source_run_id=action.id,
                    )
                except ValueError:
                    pass
            return OpenProblemActionResult(
                action=action,
                status=updated.status,
                reason="A deterministic terminal proof certificate was obtained.",
                node=updated,
                certificate=certificate,
                metadata={"search": _search_metrics(result)},
            )
        updated = self.workspace.update_node(
            node.id,
            status=(
                FrontierNodeStatus.SURVIVED
                if result.outcome in {SearchOutcome.BUDGET_EXHAUSTED, SearchOutcome.TIMEOUT}
                else FrontierNodeStatus.BLOCKED
            ),
            metadata_update={"last_proof_search": _search_metrics(result)},
        )
        return OpenProblemActionResult(
            action=action,
            status=updated.status,
            reason=f"Proof search ended with {result.outcome.value}; no proof was inferred.",
            node=updated,
            certificate=certificate,
            metadata={"search": _search_metrics(result)},
        )

    def _attempt_refutation(
        self,
        action: OpenProblemAction,
        node: FrontierNodeRecord,
    ) -> OpenProblemActionResult:
        if self.refutation_resolver is None:
            return OpenProblemActionResult(
                action=action,
                status=node.status,
                reason="No refutation environment is configured.",
                node=node,
            )
        environment = self.refutation_resolver(node.statement)
        if environment is None:
            return OpenProblemActionResult(
                action=action,
                status=node.status,
                reason="No verified refutation environment supports this frontier statement.",
                node=node,
            )
        result = ProofMCTS(environment, self.refutation_limits).search()
        certificate = result.best_path[-1].certificate if result.best_path else {}
        counterexample = _counterexample(certificate)
        if result.outcome == SearchOutcome.REFUTED and counterexample:
            updated = self.workspace.update_node(
                node.id,
                status=FrontierNodeStatus.REFUTED,
                counterexample=counterexample,
                certificate=certificate,
                metadata_update={"refutation_search": _search_metrics(result)},
            )
            return OpenProblemActionResult(
                action=action,
                status=updated.status,
                reason="A validated counterexample refuted the frontier statement.",
                node=updated,
                certificate=certificate,
                counterexample=counterexample,
                metadata={"search": _search_metrics(result)},
            )
        updated = self.workspace.update_node(
            node.id,
            status=FrontierNodeStatus.SURVIVED,
            metadata_update={"last_refutation_search": _search_metrics(result)},
        )
        return OpenProblemActionResult(
            action=action,
            status=updated.status,
            reason=(
                f"Refutation search ended with {result.outcome.value}. Failure to find a "
                "counterexample is not evidence of truth."
            ),
            node=updated,
            certificate=certificate,
            metadata={"search": _search_metrics(result)},
        )

    def _invent_sublemmas(
        self,
        action: OpenProblemAction,
        node: FrontierNodeRecord,
    ) -> OpenProblemActionResult:
        if self.lemma_generator is None:
            return OpenProblemActionResult(
                action=action,
                status=node.status,
                reason="No abductive lemma generator is configured.",
                node=node,
            )
        problem = self.workspace.get_problem(node.problem_id)
        assert problem is not None
        candidates = self.lemma_generator.propose(node.statement, problem.statement)
        created: list[str] = []
        for candidate in candidates:
            child = self.workspace.add_frontier_node(
                problem_id=node.problem_id,
                statement=candidate.statement,
                rationale=candidate.rationale,
                priority=max(0.1, node.priority * 0.9),
                source=candidate.source,
                metadata={**candidate.metadata, "invented": True, "unverified": True},
            )
            self.workspace.add_edge(
                problem_id=node.problem_id,
                source_node_id=node.id,
                target_node_id=child.id,
                kind=FrontierEdgeKind.REQUIRES,
                required=False,
                rationale="Abductive bridge candidate; dependency is not yet certified.",
            )
            created.append(child.id)
        return OpenProblemActionResult(
            action=action,
            status=node.status,
            reason=f"Generated {len(created)} independently testable sublemma candidates.",
            node=node,
            created_node_ids=created,
        )

    def _push_boundary(
        self,
        action: OpenProblemAction,
        node: FrontierNodeRecord,
    ) -> OpenProblemActionResult:
        if self.frontier_explorer is None or self.personal_mathlib is None:
            return OpenProblemActionResult(
                action=action,
                status=node.status,
                reason="Lemma frontier exploration is not configured.",
                node=node,
            )
        from math_research_agent.proof_search.knowledge import canonical_lemma_key

        lemma = self.personal_mathlib.get(canonical_lemma_key(node.statement))
        if lemma is None:
            return OpenProblemActionResult(
                action=action,
                status=node.status,
                reason="The frontier node is not an admitted PersonalMathlib lemma.",
                node=node,
            )
        attempts = self.frontier_explorer.push_boundary(
            lemma,
            FrontierDirection.STRENGTHEN_CONCLUSION,
            max_candidates=5,
        )
        created: list[str] = []
        for attempt in attempts:
            child = self.workspace.add_frontier_node(
                problem_id=node.problem_id,
                statement=attempt.candidate.statement,
                rationale=attempt.candidate.rationale,
                priority=max(0.1, node.priority * 0.85),
                source="lemma_frontier",
                metadata={
                    "frontier_status": attempt.status.value,
                    "frontier_relation": attempt.candidate.relation.value,
                },
            )
            kind = (
                FrontierEdgeKind.STRENGTHENS
                if attempt.candidate.direction == FrontierDirection.STRENGTHEN_CONCLUSION
                else FrontierEdgeKind.GENERALIZES
            )
            self.workspace.add_edge(
                problem_id=node.problem_id,
                source_node_id=node.id,
                target_node_id=child.id,
                kind=kind,
                required=False,
                rationale=attempt.candidate.relation_reason,
            )
            if attempt.admitted_lemma is not None:
                self.workspace.update_node(
                    child.id,
                    status=FrontierNodeStatus.PROVED,
                    verification_level=attempt.admitted_lemma.verification_level,
                    certificate=attempt.admitted_lemma.certificate,
                )
            elif attempt.status.value == "refuted":
                counterexample = (
                    attempt.stress_report.counterexample if attempt.stress_report else None
                )
                if counterexample:
                    self.workspace.update_node(
                        child.id,
                        status=FrontierNodeStatus.REFUTED,
                        counterexample=counterexample,
                    )
            created.append(child.id)
        return OpenProblemActionResult(
            action=action,
            status=node.status,
            reason=f"Evaluated {len(attempts)} boundary modifications.",
            node=node,
            created_node_ids=created,
        )

    def _find_analogies(
        self,
        action: OpenProblemAction,
        node: FrontierNodeRecord,
    ) -> OpenProblemActionResult:
        if self.analogy_engine is None:
            return OpenProblemActionResult(
                action=action,
                status=node.status,
                reason="Cross-domain analogy engine is not configured.",
                node=node,
            )
        problem = self.workspace.get_problem(node.problem_id)
        assert problem is not None
        assessments = self.analogy_engine.find_analogies(
            node.statement,
            declared_domain=problem.domain,
            top_k=5,
        )
        created: list[str] = []
        for assessment in assessments:
            hypothesis = assessment.proposal.generated_hypothesis
            if not hypothesis:
                continue
            child = self.workspace.add_frontier_node(
                problem_id=node.problem_id,
                statement=hypothesis,
                rationale=(
                    f"Cross-domain analogy from {assessment.source_paper.title}: "
                    f"{assessment.proposal.source_technique}"
                ),
                priority=max(0.05, node.priority * assessment.proposal.confidence * 0.8),
                source="cross_domain_analogy",
                metadata={
                    "analogy_id": assessment.id,
                    "source_paper_id": assessment.source_paper.id,
                    "planning_context_only": not assessment.generated_hypothesis_verified,
                },
            )
            self.workspace.add_edge(
                problem_id=node.problem_id,
                source_node_id=node.id,
                target_node_id=child.id,
                kind=FrontierEdgeKind.ANALOGY_SUGGESTS,
                required=False,
                rationale="Analogy-generated hypothesis; not evidence until independently verified.",
            )
            if assessment.generated_hypothesis_verified and assessment.stress_report is not None:
                self.workspace.update_node(
                    child.id,
                    status=FrontierNodeStatus.PROVED,
                    verification_level=VerificationLevel.SYMBOLIC,
                    certificate=assessment.stress_report.certificate,
                )
            created.append(child.id)
        return OpenProblemActionResult(
            action=action,
            status=node.status,
            reason=f"Generated {len(created)} falsifiable cross-domain hypothesis nodes.",
            node=node,
            created_node_ids=created,
        )

    def _force_necessity(
        self,
        action: OpenProblemAction,
        node: FrontierNodeRecord,
    ) -> OpenProblemActionResult:
        if self.forcer is None:
            return OpenProblemActionResult(
                action=action,
                status=node.status,
                reason="Adversarial necessity forcer is not configured.",
                node=node,
            )
        report = self.forcer.force_necessity(node.problem_id, node.id)
        priority = node.priority
        if report.status.value in {"logical_consequence", "current_plan_bottleneck"}:
            priority = min(1.0, priority + 0.2)
        elif report.status.value == "alternative_verified":
            priority = max(0.0, priority - 0.2)
        updated = self.workspace.update_node(
            node.id,
            priority=priority,
            metadata_update={"necessity_report": report.model_dump(mode="json")},
        )
        return OpenProblemActionResult(
            action=action,
            status=updated.status,
            reason=report.reason,
            node=updated,
            metadata={"necessity": report.model_dump(mode="json")},
        )

    def _action(
        self,
        node: FrontierNodeRecord,
        action_type: OpenProblemActionType,
        multiplier: float,
    ) -> OpenProblemAction:
        digest = hashlib.sha256(f"{node.id}\0{action_type.value}".encode("utf-8")).hexdigest()[:16]
        return OpenProblemAction(
            id=f"OPA-{digest}",
            problem_id=node.problem_id,
            node_id=node.id,
            action_type=action_type,
            label=f"{action_type.value}: {node.statement[:160]}",
            priority=max(0.0, min(1.0, node.priority * multiplier)),
        )


class OpenProblemResearchService:
    def __init__(self, environment: OpenProblemEnvironment) -> None:
        self.environment = environment

    def run_cycle(
        self,
        problem_id: str,
        *,
        max_actions: int = 10,
        allowed_action_types: set[OpenProblemActionType] | None = None,
    ) -> OpenProblemCycleResult:
        actions = self.environment.legal_actions(problem_id)
        if allowed_action_types is not None:
            actions = [item for item in actions if item.action_type in allowed_action_types]
        selected = actions[: max(0, max_actions)]
        results: list[OpenProblemActionResult] = []
        for action in selected:
            try:
                results.append(self.environment.apply_action(action))
            except Exception as exc:
                results.append(
                    OpenProblemActionResult(
                        action=action,
                        status=FrontierNodeStatus.ERROR,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                )
        return OpenProblemCycleResult(
            problem_id=problem_id,
            actions_considered=len(actions),
            actions_executed=len(results),
            results=tuple(results),
            summary=self.environment.workspace.summary(problem_id),
        )


def _verification_level(certificate: dict[str, Any]) -> VerificationLevel:
    method = str(certificate.get("method", ""))
    if method in {"lean_kernel_tactic_sequence", "lean_kernel_accepted"}:
        return VerificationLevel.FORMAL
    return VerificationLevel.SYMBOLIC


def _search_metrics(result: SearchResult) -> dict[str, Any]:
    return {
        "outcome": result.outcome.value,
        "iterations": result.iterations,
        "elapsed_ms": result.elapsed_ms,
        "nodes": len(result.dag.nodes),
        "edges": len(result.dag.edges),
        "reason": result.reason,
    }


def _counterexample(certificate: dict[str, Any]) -> dict[str, Any] | None:
    candidate = certificate.get("counterexample")
    return dict(candidate) if isinstance(candidate, dict) else None
