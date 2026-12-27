from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from math_research_agent.audit.hash_chain import AuditLogger
from math_research_agent.core.schemas import (
    BudgetAllocationRound,
    CompetitionRound,
    ComputeBudgetSummary,
    ComputeLedgerEntry,
    CriticReport,
    ExperimentResult,
    ExperimentStatus,
    FailurePatternMatch,
    FinalReport,
    Hypothesis,
    IterationRecord,
    ProblemSpec,
    ProofByAbsenceSummary,
    ProofSearchSummary,
    RunMetrics,
    Strategy,
    StrategyMemoryMatch,
    SwarmSummary,
    VerificationLevel,
    VerifierResult,
    utc_now,
)
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.research.claim_parser import parsed_claim_from_metadata


class TaskState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_problem: str
    run_metadata: dict[str, Any] = Field(default_factory=dict)
    problem_spec: ProblemSpec | None = None
    strategies: list[Strategy] = Field(default_factory=list)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    experiment_results: list[ExperimentResult] = Field(default_factory=list)
    critic_reports: list[CriticReport] = Field(default_factory=list)
    iteration_records: list[IterationRecord] = Field(default_factory=list)
    competition_rounds: list[CompetitionRound] = Field(default_factory=list)
    memory_matches: list[StrategyMemoryMatch] = Field(default_factory=list)
    failure_pattern_matches: list[FailurePatternMatch] = Field(default_factory=list)
    budget_allocations: list[BudgetAllocationRound] = Field(default_factory=list)
    compute_budget: ComputeBudgetSummary = Field(default_factory=ComputeBudgetSummary)
    swarm_summary: SwarmSummary = Field(default_factory=SwarmSummary)
    proof_search_summary: ProofSearchSummary = Field(default_factory=ProofSearchSummary)
    proof_by_absence_summaries: list[ProofByAbsenceSummary] = Field(default_factory=list)
    run_metrics: RunMetrics = Field(default_factory=RunMetrics)
    final_report: FinalReport | None = None
    event_log: list[dict[str, Any]] = Field(default_factory=list)

    _audit_logger: AuditLogger | None = PrivateAttr(default=None)
    _audit_fail_closed: bool = PrivateAttr(default=False)

    def attach_audit_logger(
        self,
        audit_logger: AuditLogger,
        *,
        fail_closed: bool = False,
    ) -> None:
        self._audit_logger = audit_logger
        self._audit_fail_closed = fail_closed

    def add_event(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        event = {
            "timestamp": utc_now().isoformat(),
            "event_type": event_type,
            "payload": payload or {},
        }
        self.event_log.append(event)
        if self._audit_logger is None:
            return
        try:
            record = self._audit_logger.append(event_type, event)
            event["audit_sequence"] = record.sequence
            event["audit_hash"] = record.event_hash
        except Exception as exc:
            event["audit_error"] = str(exc)
            if self._audit_fail_closed:
                raise

    def add_hypothesis(self, hypothesis: Hypothesis) -> None:
        if self.get_hypothesis(hypothesis.id) is not None:
            raise ValueError(f"Hypothesis with id {hypothesis.id!r} already exists.")
        self.hypotheses.append(hypothesis)
        self.add_event(
            "hypothesis_added",
            {"hypothesis_id": hypothesis.id, "claim": hypothesis.claim},
        )

    def update_hypothesis(self, hypothesis: Hypothesis) -> None:
        for index, existing in enumerate(self.hypotheses):
            if existing.id == hypothesis.id:
                hypothesis.updated_at = utc_now()
                self.hypotheses[index] = hypothesis
                self.add_event("hypothesis_updated", {"hypothesis_id": hypothesis.id})
                return
        raise ValueError(f"Unknown hypothesis id {hypothesis.id!r}.")

    def get_hypothesis(self, hypothesis_id: str) -> Hypothesis | None:
        for hypothesis in self.hypotheses:
            if hypothesis.id == hypothesis_id:
                return hypothesis
        return None

    def add_experiment_result(self, result: ExperimentResult) -> None:
        hypothesis = self.get_hypothesis(result.hypothesis_id)
        if hypothesis is None:
            raise ValueError(f"Unknown hypothesis id {result.hypothesis_id!r}.")

        self.experiment_results.append(result)
        hypothesis.experiments.append(result)
        evidence_statuses = {
            ExperimentStatus.PASSED,
            ExperimentStatus.FAILED,
            ExperimentStatus.COUNTEREXAMPLE_FOUND,
            ExperimentStatus.SYMBOLIC_SUPPORT,
            ExperimentStatus.FORMAL_ACCEPTED,
        }
        if (
            result.status in evidence_statuses
            and result.output_data.get("claim_support") is not False
        ):
            hypothesis.score_history.append(result.score_delta)
            hypothesis.evidence_count += 1
        parsed_claim = parsed_claim_from_metadata(hypothesis.metadata)
        if is_any_trusted_counterexample(parsed_claim, result):
            hypothesis.counterexamples.append(result.counterexample)
        hypothesis.updated_at = utc_now()
        self.add_event(
            "experiment_result_added",
            {
                "experiment_id": result.id,
                "hypothesis_id": result.hypothesis_id,
                "tool_name": result.tool_name,
                "status": result.status.value,
                "verification_level": int(result.verification_level),
                "error": result.error,
            },
        )

    def add_verifier_result(self, result: VerifierResult) -> None:
        hypothesis = self.get_hypothesis(result.hypothesis_id)
        if hypothesis is None:
            raise ValueError(f"Unknown hypothesis id {result.hypothesis_id!r}.")

        hypothesis.verifier_results.append(result)
        if result.level != VerificationLevel.UNCHECKED:
            hypothesis.score_history.append(result.score_delta)
            hypothesis.evidence_count += 1
        hypothesis.updated_at = utc_now()
        self.add_event(
            "verifier_result_added",
            {
                "verifier_result_id": result.id,
                "hypothesis_id": result.hypothesis_id,
                "level": int(result.level),
                "supports_claim": result.supports_claim,
                "proof_available": result.proof_available,
            },
        )

    def add_critic_report(self, report: CriticReport) -> None:
        self.critic_reports.append(report)
        self.add_event(
            "critic_report_added",
            {"critic_report_id": report.id, "issue_count": len(report.issues)},
        )
    def add_competition_round(self, competition: CompetitionRound) -> None:
        self.competition_rounds.append(competition)
        self.add_event(
            "hypothesis_competition_completed",
            {
                "round_index": competition.round_index,
                "leader_hypothesis_id": competition.leader_hypothesis_id,
                "standing_count": len(competition.standings),
                "deprecated_hypothesis_ids": competition.deprecated_hypothesis_ids,
                "ranking_assigns_truth": False,
            },
        )

    def add_proof_by_absence_summary(self, summary: ProofByAbsenceSummary) -> None:
        self.proof_by_absence_summaries.append(summary)
        self.add_event(
            "proof_by_absence_completed",
            {
                "hypothesis_id": summary.hypothesis_id,
                "status": summary.status.value,
                "invariant_count": len(summary.invariants),
                "attack_count": len(summary.attacks),
                "closure_backend_count": len(summary.closure_backend_diagnostics),
                "closure_backend_closed": sum(
                    item.status.value == "closed" and item.exact
                    for item in summary.closure_backend_diagnostics
                ),
                "exact_closure": summary.exact_closure,
                "completeness_verified": summary.completeness_verified,
                "verification_level": int(summary.verification_level),
                "llm_attack_provider_invocations": (
                    summary.llm_attack_provider_invocations
                ),
                "llm_attack_requests": summary.llm_attack_requests,
                "llm_attack_successful_requests": (
                    summary.llm_attack_successful_requests
                ),
                "llm_attack_failed_requests": summary.llm_attack_failed_requests,
                "llm_attack_token_exhausted_requests": (
                    summary.llm_attack_token_exhausted_requests
                ),
            },
        )
        for diagnostic in summary.mining_diagnostics:
            self.add_event(
                "proof_by_absence_miner_diagnostic",
                {
                    "hypothesis_id": summary.hypothesis_id,
                    **diagnostic.model_dump(mode="json"),
                },
            )
        for backend in summary.closure_backend_diagnostics:
            self.add_event(
                "proof_by_absence_closure_backend",
                {
                    "hypothesis_id": summary.hypothesis_id,
                    **backend.model_dump(mode="json"),
                },
            )
        for invariant in summary.invariants:
            self.add_event(
                "proof_by_absence_invariant",
                {
                    "hypothesis_id": summary.hypothesis_id,
                    "invariant_id": invariant.id,
                    "kind": invariant.kind,
                    "verified": invariant.verified,
                    "verification_level": int(invariant.verification_level),
                    "dependencies": invariant.dependencies,
                    "certificate": invariant.certificate,
                },
            )
        resolutions = {item.attack_id: item for item in summary.attack_resolutions}
        for attack in summary.attacks:
            resolution = resolutions.get(attack.id)
            self.add_event(
                "proof_by_absence_attack",
                {
                    "hypothesis_id": summary.hypothesis_id,
                    "attack": attack.model_dump(mode="json"),
                    "resolution": (
                        resolution.model_dump(mode="json") if resolution is not None else None
                    ),
                },
            )

    def set_memory_matches(self, matches: list[StrategyMemoryMatch]) -> None:
        self.memory_matches = list(matches)
        self.add_event(
            "strategy_memory_recalled",
            {
                "match_count": len(matches),
                "memory_ids": [match.record.id for match in matches],
                "memory_is_evidence": False,
            },
        )


    def set_failure_pattern_matches(self, matches: list[FailurePatternMatch]) -> None:
        self.failure_pattern_matches = list(matches)
        self.add_event(
            "negative_knowledge_recalled",
            {
                "match_count": len(matches),
                "pattern_ids": [match.pattern.id for match in matches],
                "negative_memory_is_evidence": False,
            },
        )

    def initialize_compute_budget(self, total_units: int, *, enabled: bool) -> None:
        self.compute_budget = ComputeBudgetSummary(
            enabled=enabled,
            total_units=total_units if enabled else 0,
            spent_units=0,
            remaining_units=total_units if enabled else 0,
        )
        self.add_event(
            "compute_budget_initialized",
            self.compute_budget.model_dump(mode="json"),
        )

    def add_budget_allocation(self, allocation: BudgetAllocationRound) -> None:
        self.budget_allocations.append(allocation)
        self.add_event(
            "verification_budget_allocated",
            {
                "iteration": allocation.iteration,
                "decision_index": allocation.decision_index,
                "available_before": allocation.available_before,
                "actions": [action.model_dump(mode="json") for action in allocation.actions],
                "skipped_hypothesis_ids": allocation.skipped_hypothesis_ids,
            },
        )

    def spend_compute(
        self,
        *,
        stage: str,
        units: int,
        status: str,
        hypothesis_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ComputeLedgerEntry:
        if units < 0:
            raise ValueError("Compute units must be nonnegative.")
        if self.compute_budget.enabled and units > self.compute_budget.remaining_units:
            raise ValueError("Compute budget would be exceeded.")
        entry = ComputeLedgerEntry(
            sequence=len(self.compute_budget.entries) + 1,
            hypothesis_id=hypothesis_id,
            stage=stage,
            units=units,
            status=status,
            metadata=metadata or {},
        )
        self.compute_budget.entries.append(entry)
        if self.compute_budget.enabled:
            self.compute_budget.spent_units += units
            self.compute_budget.remaining_units -= units
        self.add_event(
            "compute_budget_spent",
            entry.model_dump(mode="json")
            | {"remaining_units": self.compute_budget.remaining_units},
        )
        return entry

    def set_swarm_summary(self, summary: SwarmSummary) -> None:
        self.swarm_summary = summary
        self.add_event(
            "hypothesis_swarm_completed",
            {
                "requested_agents": summary.requested_agents,
                "completed_agents": summary.completed_agents,
                "generated_candidates": summary.generated_candidates,
                "deduplicated_candidates": summary.deduplicated_candidates,
                "agent_statuses": {
                    run.agent_id: run.status.value for run in summary.agent_runs
                },
            },
        )

    def set_proof_search_summary(self, summary: ProofSearchSummary) -> None:
        self.proof_search_summary = summary
        self.add_event(
            "proof_search_summary_set",
            {
                "outcome": summary.outcome.value,
                "iterations": summary.iterations,
                "node_count": summary.node_count,
                "edge_count": summary.edge_count,
            },
        )

