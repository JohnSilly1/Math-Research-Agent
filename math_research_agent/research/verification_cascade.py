from __future__ import annotations

from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    CriticIssue,
    CriticReport,
    CriticSeverity,
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.math_tools.verifier import Verifier
from math_research_agent.research.budget_allocator import BudgetAllocator
from math_research_agent.research.claim_parser import parsed_claim_from_metadata
from math_research_agent.research.candidate_contradictions import CandidateContradictionPropagator
from math_research_agent.research.critic import Critic
from math_research_agent.research.experiment_runner import ExperimentRunner
from math_research_agent.proof_search.absence import ProofByAbsenceEngine


class VerificationCascade:
    """Cheap falsification -> symbolic support -> critic gate -> optional Lean."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        runner: ExperimentRunner,
        verifier: Verifier,
        critic: Critic,
        allocator: BudgetAllocator | None = None,
        proof_by_absence_engine: ProofByAbsenceEngine | None = None,
        contradiction_propagator: CandidateContradictionPropagator | None = None,
    ) -> None:
        self.config = config
        self.runner = runner
        self.verifier = verifier
        self.critic = critic
        self.allocator = allocator or BudgetAllocator(config)
        self.proof_by_absence_engine = proof_by_absence_engine
        self.contradiction_propagator = (
            contradiction_propagator or CandidateContradictionPropagator()
        )

    def run_iteration(
        self,
        state: TaskState,
        hypotheses: list[Hypothesis],
        *,
        iteration: int,
        max_results: int,
        formal_backend_available: bool,
    ) -> tuple[list[ExperimentResult], CriticReport]:
        experiments: list[ExperimentResult] = []
        derived_results: list[ExperimentResult] = []
        excluded: set[str] = set()
        decision_index = 0

        while len(experiments) < max_results and state.compute_budget.remaining_units > 0:
            allocation = self.allocator.allocate_one(
                hypotheses,
                available_units=state.compute_budget.remaining_units,
                iteration=iteration,
                decision_index=decision_index,
                formal_only=False,
                formal_backend_available=formal_backend_available,
                excluded_hypothesis_ids=excluded,
            )
            state.add_budget_allocation(allocation)
            decision_index += 1
            if not allocation.actions:
                break
            action = allocation.actions[0]
            hypothesis = state.get_hypothesis(action.hypothesis_id)
            if hypothesis is None:
                excluded.add(action.hypothesis_id)
                continue
            result = self.runner.run_requests(
                state,
                hypothesis,
                [action.request_name],
                max_results=1,
            )[0]
            experiments.append(result)
            reused = result.output_data.get("_evidence_reused") is True
            state.spend_compute(
                stage=action.request_name,
                units=0 if reused else action.allocated_units,
                status="cache_hit" if reused else result.status.value,
                hypothesis_id=hypothesis.id,
                metadata={
                    "experiment_id": result.id,
                    "priority_score": action.priority_score,
                    "evidence_reused": reused,
                },
            )
            self.allocator.calibrator.calibrate(hypothesis)
            state.add_event(
                "hypothesis_confidence_calibrated",
                {"hypothesis_id": hypothesis.id, "confidence": hypothesis.confidence},
            )
            newly_derived = self.contradiction_propagator.propagate(state, hypotheses)
            if newly_derived:
                derived_results.extend(newly_derived)
                excluded.update(item.hypothesis_id for item in newly_derived)
            if self._must_stop_hypothesis(hypothesis, result):
                excluded.add(hypothesis.id)
                state.add_event(
                    "verification_cascade_early_exit",
                    {
                        "hypothesis_id": hypothesis.id,
                        "after_request": action.request_name,
                        "status": result.status.value,
                    },
                )

        for hypothesis in hypotheses:
            if hypothesis.experiments:
                state.add_verifier_result(self.verifier.verify(hypothesis))
                self.allocator.calibrator.calibrate(hypothesis)

        newly_derived = self.contradiction_propagator.propagate(state, hypotheses)
        if newly_derived:
            derived_results.extend(newly_derived)
            excluded.update(item.hypothesis_id for item in newly_derived)
            for target_id in {item.hypothesis_id for item in newly_derived}:
                target = state.get_hypothesis(target_id)
                if target is not None:
                    state.add_verifier_result(self.verifier.verify(target))
                    self.allocator.calibrator.calibrate(target)

        if (
            self.config.proof_by_absence_enabled
            and self.proof_by_absence_engine is not None
            and len(experiments) < max_results
        ):
            for hypothesis in hypotheses:
                if len(experiments) >= max_results:
                    break
                if not self.proof_by_absence_engine.should_run(state.problem_spec, hypothesis):
                    continue
                cost = self.config.proof_by_absence_cost_units
                if state.compute_budget.remaining_units < cost:
                    state.add_event(
                        "proof_by_absence_budget_blocked",
                        {
                            "hypothesis_id": hypothesis.id,
                            "required_units": cost,
                            "remaining_units": state.compute_budget.remaining_units,
                        },
                    )
                    break
                summary, result = self.proof_by_absence_engine.run(state.problem_spec, hypothesis)
                hypothesis.metadata["proof_by_absence_attempted"] = True
                state.add_proof_by_absence_summary(summary)
                state.add_experiment_result(result)
                state.spend_compute(
                    stage="proof_by_absence",
                    units=cost,
                    status=result.status.value,
                    hypothesis_id=hypothesis.id,
                    metadata={
                        "experiment_id": result.id,
                        "status": summary.status.value,
                        "exact_closure": summary.exact_closure,
                    },
                )
                experiments.append(result)
                state.add_verifier_result(self.verifier.verify(hypothesis))
                self.allocator.calibrator.calibrate(hypothesis)

        gate_report = self._critic_gate(state, hypotheses, iteration)
        blocked = {
            issue.hypothesis_id
            for issue in gate_report.issues
            if issue.blocking and issue.hypothesis_id is not None
        }
        state.add_event(
            "formal_critic_gate_completed",
            {
                "iteration": iteration,
                "blocking_hypothesis_ids": sorted(blocked),
                "formal_allowed_hypothesis_ids": sorted(
                    hypothesis.id for hypothesis in hypotheses if hypothesis.id not in blocked
                ),
            },
        )

        while (
            len(experiments) < max_results
            and state.compute_budget.remaining_units > 0
            and formal_backend_available
        ):
            allocation = self.allocator.allocate_one(
                hypotheses,
                available_units=state.compute_budget.remaining_units,
                iteration=iteration,
                decision_index=decision_index,
                critic_reports=[gate_report],
                formal_only=True,
                formal_backend_available=True,
                blocked_hypothesis_ids={item for item in blocked if item is not None},
                excluded_hypothesis_ids=excluded,
            )
            state.add_budget_allocation(allocation)
            decision_index += 1
            if not allocation.actions:
                break
            action = allocation.actions[0]
            hypothesis = state.get_hypothesis(action.hypothesis_id)
            if hypothesis is None:
                excluded.add(action.hypothesis_id)
                continue
            result = self.runner.run_requests(
                state,
                hypothesis,
                [action.request_name],
                max_results=1,
            )[0]
            experiments.append(result)
            reused = result.output_data.get("_evidence_reused") is True
            state.spend_compute(
                stage=action.request_name,
                units=0 if reused else action.allocated_units,
                status="cache_hit" if reused else result.status.value,
                hypothesis_id=hypothesis.id,
                metadata={
                    "experiment_id": result.id,
                    "critic_gate": gate_report.id,
                    "evidence_reused": reused,
                },
            )
            state.add_verifier_result(self.verifier.verify(hypothesis))
            self.allocator.calibrator.calibrate(hypothesis, [gate_report])
            excluded.add(hypothesis.id)

        # Formal adapters can be the first stage to produce an exact concrete witness.  Propagate
        # it before the iteration returns; otherwise the agent may stop on a formal result while a
        # contradictory synthesis candidate remains eligible for ranking or reporting.
        newly_derived = self.contradiction_propagator.propagate(state, hypotheses)
        if newly_derived:
            derived_results.extend(newly_derived)
            for target_id in {item.hypothesis_id for item in newly_derived}:
                target = state.get_hypothesis(target_id)
                if target is not None:
                    state.add_verifier_result(self.verifier.verify(target))
                    self.allocator.calibrator.calibrate(target, [gate_report])

        return [*experiments, *derived_results], gate_report

    def _critic_gate(
        self,
        state: TaskState,
        hypotheses: list[Hypothesis],
        iteration: int,
    ) -> CriticReport:
        cost = self.allocator.costs.critic
        report_id = f"C{iteration + 1}"
        if state.compute_budget.remaining_units < cost:
            return CriticReport(
                id=report_id,
                issues=[
                    CriticIssue(
                        id=f"CI-{report_id}-budget-exhausted",
                        severity=CriticSeverity.ERROR,
                        message="Critic review was blocked because the compute budget was exhausted.",
                        blocking=True,
                        suggested_fix="Increase compute_budget_units or stop before formal proving.",
                    )
                ],
                summary="Formal proving is blocked without a completed critic gate.",
            )
        state.spend_compute(
            stage="critic_review",
            units=cost,
            status="completed",
            metadata={"iteration": iteration},
        )
        return self.critic.review(
            state,
            hypothesis_ids={hypothesis.id for hypothesis in hypotheses},
            report_id=report_id,
        )

    @staticmethod
    def _must_stop_hypothesis(
        hypothesis: Hypothesis,
        result: ExperimentResult,
    ) -> bool:
        parsed = parsed_claim_from_metadata(hypothesis.metadata)
        if is_any_trusted_counterexample(parsed, result):
            return True
        return result.status in {
            ExperimentStatus.ERROR,
            ExperimentStatus.FAILED,
            ExperimentStatus.COUNTEREXAMPLE_FOUND,
        }
