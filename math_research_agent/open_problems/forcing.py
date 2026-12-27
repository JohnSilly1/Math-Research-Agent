from __future__ import annotations

from collections.abc import Callable

from math_research_agent.open_problems.models import NecessityReport, NecessityStatus
from math_research_agent.open_problems.workspace import OpenProblemWorkspace
from math_research_agent.proof_search.engine import SearchResult
from math_research_agent.proof_search.models import SearchOutcome


ImplicationProver = Callable[[str, str], SearchResult | None]


class AdversarialForcer:
    """Distinguish logical necessity from necessity inside the current research map."""

    def __init__(
        self,
        workspace: OpenProblemWorkspace,
        *,
        implication_prover: ImplicationProver | None = None,
    ) -> None:
        self.workspace = workspace
        self.implication_prover = implication_prover

    def force_necessity(self, problem_id: str, lemma_node_id: str) -> NecessityReport:
        problem = self.workspace.get_problem(problem_id)
        lemma = self.workspace.get_node(lemma_node_id)
        if problem is None or lemma is None or lemma.problem_id != problem_id:
            raise ValueError("Unknown problem/lemma pair.")

        implication: SearchResult | None = None
        if self.implication_prover is not None:
            implication = self.implication_prover(problem.statement, lemma.statement)
            if implication is not None and implication.outcome == SearchOutcome.PROVED:
                certificate = implication.best_path[-1].certificate if implication.best_path else {}
                report = NecessityReport(
                    problem_id=problem_id,
                    lemma_node_id=lemma_node_id,
                    status=NecessityStatus.LOGICAL_CONSEQUENCE,
                    reason=(
                        "A verified implication proof established that the open-problem statement "
                        "logically entails this lemma. This does not prove that every human or "
                        "formal proof must explicitly use the lemma."
                    ),
                    implication_certificate=certificate,
                    mathematical_necessity_proved=True,
                )
                self.workspace.record_event(problem_id, "necessity_report", report.model_dump(mode="json"))
                return report
            if implication is not None and implication.outcome == SearchOutcome.REFUTED:
                report = NecessityReport(
                    problem_id=problem_id,
                    lemma_node_id=lemma_node_id,
                    status=NecessityStatus.REFUTED,
                    reason="The proposed implication from the open problem to the lemma was refuted.",
                    implication_certificate=(
                        implication.best_path[-1].certificate if implication.best_path else {}
                    ),
                )
                self.workspace.record_event(problem_id, "necessity_report", report.model_dump(mode="json"))
                return report

        plans = self.workspace.list_plans(problem_id, active_only=True)
        active_ids = [plan.id for plan in plans]
        verified_alternatives: list[str] = []
        for plan in plans:
            if lemma_node_id in plan.node_ids:
                continue
            nodes = [self.workspace.get_node(node_id) for node_id in plan.node_ids]
            if nodes and all(node is not None and node.status.value == "proved" for node in nodes):
                verified_alternatives.append(plan.id)
        if verified_alternatives:
            report = NecessityReport(
                problem_id=problem_id,
                lemma_node_id=lemma_node_id,
                status=NecessityStatus.ALTERNATIVE_VERIFIED,
                reason=(
                    "At least one currently registered plan excludes the lemma and all of its "
                    "listed obligations are independently proved. This refutes structural "
                    "necessity inside the current workspace, not a universal mathematical claim."
                ),
                alternative_plan_ids=verified_alternatives,
                active_plan_ids=active_ids,
            )
        elif plans and all(lemma_node_id in plan.node_ids for plan in plans):
            report = NecessityReport(
                problem_id=problem_id,
                lemma_node_id=lemma_node_id,
                status=NecessityStatus.CURRENT_PLAN_BOTTLENECK,
                reason=(
                    "The lemma occurs in every active registered research plan. This is a "
                    "structural bottleneck of the current plan library only; mathematical "
                    "necessity was not proved."
                ),
                active_plan_ids=active_ids,
                structural_necessity_only=True,
            )
        else:
            report = NecessityReport(
                problem_id=problem_id,
                lemma_node_id=lemma_node_id,
                status=NecessityStatus.UNKNOWN,
                reason=(
                    "No verified implication and no decisive plan-level alternative were found."
                ),
                active_plan_ids=active_ids,
            )
        self.workspace.record_event(problem_id, "necessity_report", report.model_dump(mode="json"))
        return report
