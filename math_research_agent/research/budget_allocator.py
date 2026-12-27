from __future__ import annotations

import math
import random
from dataclasses import dataclass

from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    BudgetAllocationRound,
    CriticReport,
    ExperimentStatus,
    Hypothesis,
    HypothesisStatus,
    VerificationAction,
    VerificationLevel,
)
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.research.candidate_contradictions import (
    candidate_refutation_target_count,
)
from math_research_agent.research.claim_parser import Quantifier, parsed_claim_from_metadata
from math_research_agent.research.tool_routing import route_tools_for_hypothesis


@dataclass(frozen=True, slots=True)
class VerificationCostModel:
    counterexample: int = 1
    critic: int = 2
    bounded: int = 5
    symbolic: int = 20
    formal: int = 100

    @classmethod
    def from_config(cls, config: AgentConfig) -> VerificationCostModel:
        return cls(
            counterexample=config.counterexample_cost_units,
            critic=config.critic_cost_units,
            bounded=config.bounded_cost_units,
            symbolic=config.symbolic_cost_units,
            formal=config.formal_cost_units,
        )

    def cost_for(self, request_name: str) -> int:
        if request_name == "counterexample_search":
            return self.counterexample
        if request_name in {"bounded_integer_testing", "candidate_falsification"}:
            return self.bounded
        if request_name == "formal_proof":
            return self.formal
        return self.symbolic

    def target_for(self, request_name: str) -> VerificationLevel:
        if request_name == "formal_proof":
            return VerificationLevel.FORMAL
        if request_name in {
            "symbolic_factorization",
            "algebra_solve",
            "inequality_rewrite",
            "candidate_symbolic_check",
        }:
            return VerificationLevel.SYMBOLIC
        if request_name in {"bounded_integer_testing", "candidate_falsification"}:
            # Exhaustive only inside the configured sample window; for an unbounded
            # universal claim this remains sampled evidence.
            return VerificationLevel.SAMPLED_TESTS
        return VerificationLevel.SAMPLED_TESTS


class ConfidenceCalibrator:
    """Calibrates research confidence from evidence, never from LLM self-report."""

    _base = {
        VerificationLevel.UNCHECKED: 0.50,
        VerificationLevel.LLM_ONLY: 0.50,
        VerificationLevel.SAMPLED_TESTS: 0.62,
        VerificationLevel.BOUNDED_EXHAUSTIVE: 0.72,
        VerificationLevel.SYMBOLIC: 0.78,
        VerificationLevel.FORMAL: 1.00,
    }

    def calibrate(
        self,
        hypothesis: Hypothesis,
        critic_reports: list[CriticReport] | None = None,
    ) -> float:
        parsed = parsed_claim_from_metadata(hypothesis.metadata)
        if any(
            is_any_trusted_counterexample(parsed, experiment)
            for experiment in hypothesis.experiments
        ):
            hypothesis.confidence = 0.0
            return 0.0

        levels = [result.level for result in hypothesis.verifier_results]
        levels.extend(experiment.verification_level for experiment in hypothesis.experiments)
        max_level = max(levels, default=VerificationLevel.UNCHECKED)
        confidence = self._base[max_level]

        if hypothesis.experiments and all(
            experiment.status
            in {
                ExperimentStatus.ERROR,
                ExperimentStatus.SKIPPED,
                ExperimentStatus.UNSUPPORTED,
                ExperimentStatus.FAILED,
            }
            for experiment in hypothesis.experiments
        ):
            confidence = min(confidence, 0.15)
        if any(
            experiment.status == ExperimentStatus.FORMAL_REJECTED
            for experiment in hypothesis.experiments
        ):
            confidence = min(confidence, 0.76)

        blocking = sum(
            issue.blocking and issue.hypothesis_id in {None, hypothesis.id}
            for report in (critic_reports or [])
            for issue in report.issues
        )
        if blocking:
            confidence = min(confidence, 0.20)
        hypothesis.confidence = max(0.0, min(1.0, confidence))
        return hypothesis.confidence


class BudgetAllocator:
    """Deterministic EVI/UCB allocator with bounded epsilon exploration."""

    _request_order = (
        "candidate_falsification",
        "counterexample_search",
        "bounded_integer_testing",
        "candidate_symbolic_check",
        "symbolic_factorization",
        "algebra_solve",
        "inequality_rewrite",
        "formal_proof",
    )
    _tool_to_request = {
        "candidate_falsification": "candidate_falsification",
        "candidate_symbolic_check": "candidate_symbolic_check",
        "candidate_validation": "candidate_falsification",
        "counterexample_search": "counterexample_search",
        "bounded_integer_divisibility": "bounded_integer_testing",
        "sympy_factor": "symbolic_factorization",
        "algebra_solve": "algebra_solve",
        "inequality_rewrite": "inequality_rewrite",
        "lean4_formal_prover": "formal_proof",
    }

    def __init__(
        self,
        config: AgentConfig,
        *,
        calibrator: ConfidenceCalibrator | None = None,
    ) -> None:
        self.config = config
        self.costs = VerificationCostModel.from_config(config)
        self.calibrator = calibrator or ConfidenceCalibrator()
        self._random = random.Random(config.budget_random_seed)
        self._pulls: dict[str, int] = {}
        self._total_pulls = 0

    def allocate_one(
        self,
        hypotheses: list[Hypothesis],
        *,
        available_units: int,
        iteration: int,
        decision_index: int,
        critic_reports: list[CriticReport] | None = None,
        formal_only: bool = False,
        formal_backend_available: bool = False,
        blocked_hypothesis_ids: set[str] | None = None,
        excluded_hypothesis_ids: set[str] | None = None,
    ) -> BudgetAllocationRound:
        blocked = blocked_hypothesis_ids or set()
        excluded = excluded_hypothesis_ids or set()
        candidates: list[VerificationAction] = []
        skipped: list[str] = []
        for hypothesis in hypotheses:
            action = self._next_action(
                hypothesis,
                available_units=available_units,
                critic_reports=critic_reports or [],
                formal_only=formal_only,
                formal_backend_available=formal_backend_available,
                blocked=hypothesis.id in blocked,
                excluded=hypothesis.id in excluded,
            )
            if action is None:
                skipped.append(hypothesis.id)
            else:
                candidates.append(action)

        lifecycle_candidates: list[VerificationAction] = []
        has_cross_candidate_priority = False
        by_id = {hypothesis.id: hypothesis for hypothesis in hypotheses}
        for action in candidates:
            hypothesis = by_id.get(action.hypothesis_id)
            refutation_targets = (
                candidate_refutation_target_count(hypothesis, hypotheses)
                if hypothesis is not None
                and action.request_name
                in {"candidate_falsification", "candidate_symbolic_check"}
                else 0
            )
            if refutation_targets:
                has_cross_candidate_priority = True
                lifecycle_bonus = min(0.25, 0.10 + 0.02 * (refutation_targets - 1))
                action = action.model_copy(
                    update={
                        "priority_score": action.priority_score + lifecycle_bonus,
                        "reason": (
                            f"{action.reason} Candidate-lifecycle bonus={lifecycle_bonus:.4f}: "
                            f"exact admitted answer coverage could refute "
                            f"{refutation_targets} narrower candidate(s) after a validated witness."
                        ),
                    }
                )
            lifecycle_candidates.append(action)
        candidates = lifecycle_candidates

        chosen: VerificationAction | None = None
        if candidates:
            # Exact admitted-set coverage is a lifecycle dependency, not an EVI guess.  Do not
            # let epsilon exploration spend tools on a candidate that a pending validated witness
            # may eliminate for free. Exploration resumes after the dependency is resolved.
            exploratory = (
                not has_cross_candidate_priority
                and len(candidates) > 1
                and self._random.random() < self.config.budget_exploration_epsilon
            )
            if exploratory:
                chosen = self._random.choice(candidates).model_copy(
                    update={"exploration": True}
                )
            else:
                chosen = max(
                    candidates,
                    key=lambda action: (
                        action.priority_score,
                        action.confidence,
                        -action.estimated_cost,
                        action.hypothesis_id,
                    ),
                )
            self._pulls[chosen.hypothesis_id] = self._pulls.get(chosen.hypothesis_id, 0) + 1
            self._total_pulls += 1

        return BudgetAllocationRound(
            iteration=iteration,
            decision_index=decision_index,
            available_before=available_units,
            actions=[chosen] if chosen is not None else [],
            skipped_hypothesis_ids=sorted(set(skipped)),
        )

    def _next_action(
        self,
        hypothesis: Hypothesis,
        *,
        available_units: int,
        critic_reports: list[CriticReport],
        formal_only: bool,
        formal_backend_available: bool,
        blocked: bool,
        excluded: bool,
    ) -> VerificationAction | None:
        if excluded or hypothesis.status in {
            HypothesisStatus.REFUTED,
            HypothesisStatus.DEPRECATED,
            HypothesisStatus.PROVEN,
        }:
            return None
        parsed = parsed_claim_from_metadata(hypothesis.metadata)
        if any(
            is_any_trusted_counterexample(parsed, experiment)
            for experiment in hypothesis.experiments
        ):
            return None

        attempted = self._attempted_requests(hypothesis)
        route = route_tools_for_hypothesis(
            hypothesis,
            hypothesis.tests_to_run,
            parsed_claim=parsed,
        )
        requested = set(route.selected)
        ordered = [name for name in self._request_order if name in requested]
        if formal_only:
            ordered = [name for name in ordered if name == "formal_proof"]
        else:
            ordered = [name for name in ordered if name != "formal_proof"]

        next_request = next((name for name in ordered if name not in attempted), None)
        if next_request is None:
            return None
        cost = self.costs.cost_for(next_request)
        if cost > available_units:
            return None

        confidence = self.calibrator.calibrate(hypothesis, critic_reports)
        current_level = self._current_level(hypothesis)
        if next_request == "formal_proof":
            if not formal_backend_available or blocked:
                return None
            if (
                self.config.cascade_require_symbolic_before_formal
                and current_level < VerificationLevel.SYMBOLIC
            ):
                return None
            if confidence < self.config.formal_min_confidence:
                return None

        evi = confidence * (1.0 - confidence)
        pulls = self._pulls.get(hypothesis.id, 0)
        ucb_bonus = self.config.budget_ucb_coefficient * math.sqrt(
            math.log(self._total_pulls + 2.0) / (pulls + 1.0)
        )
        priority = (evi / cost) + ucb_bonus
        if priority < self.config.budget_evi_threshold:
            return None
        reason = (
            f"EVI={evi:.4f}, cost={cost}, UCB={ucb_bonus:.4f}; "
            f"advance {current_level.name} -> {self.costs.target_for(next_request).name}."
        )
        if parsed is not None and parsed.quantifier == Quantifier.FOR_ALL:
            reason += " Universal claim keeps falsification ahead of expensive proof search."
        return VerificationAction(
            hypothesis_id=hypothesis.id,
            request_name=next_request,
            from_level=current_level,
            target_level=self.costs.target_for(next_request),
            estimated_cost=cost,
            allocated_units=cost,
            confidence=confidence,
            expected_value_of_information=evi,
            priority_score=priority,
            ucb_bonus=ucb_bonus,
            reason=reason,
        )

    def _attempted_requests(self, hypothesis: Hypothesis) -> set[str]:
        attempted: set[str] = set()
        for experiment in hypothesis.experiments:
            request_name = experiment.input_data.get("request_name")
            if isinstance(request_name, str):
                attempted.add(request_name)
                continue
            mapped = self._tool_to_request.get(experiment.tool_name)
            if mapped is not None:
                attempted.add(mapped)
        return attempted

    @staticmethod
    def _current_level(hypothesis: Hypothesis) -> VerificationLevel:
        levels = [result.level for result in hypothesis.verifier_results]
        levels.extend(experiment.verification_level for experiment in hypothesis.experiments)
        return max(levels, default=VerificationLevel.UNCHECKED)
