from __future__ import annotations

import math
from datetime import datetime

from math_research_agent.core.schemas import (
    ArenaStanding,
    CompetitionRound,
    CriticReport,
    ExperimentStatus,
    Hypothesis,
    HypothesisStatus,
    VerificationLevel,
    utc_now,
)
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.research.claim_parser import parsed_claim_from_metadata
from math_research_agent.research.obligation_evidence import obligation_coverage_key


class EpistemicArena:
    def __init__(
        self,
        base_margin: float = 0.20,
        decay_factor: float = 0.95,
        min_evidence_for_deprecation: int = 3,
        rolling_window: int = 10,
    ) -> None:
        self.base_margin = base_margin
        self.decay_factor = decay_factor
        self.min_evidence_for_deprecation = min_evidence_for_deprecation
        self.rolling_window = rolling_window

    def rolling_average(self, values: list[float]) -> float:
        if not values:
            return 0.0
        window = values[-self.rolling_window :]
        return sum(window) / len(window)

    def effective_score(self, hypothesis: Hypothesis) -> float:
        return self.rolling_average(hypothesis.score_history)

    def effective_evidence(self, hypothesis: Hypothesis, now: datetime | None = None) -> float:
        reference_time = now or utc_now()
        age_days = max(0.0, (reference_time - hypothesis.created_at).total_seconds() / 86400.0)
        return hypothesis.evidence_count * (self.decay_factor**age_days)

    def adaptive_margin(self, hypothesis: Hypothesis) -> float:
        evidence = max(1.0, self.effective_evidence(hypothesis))
        return self.base_margin / math.sqrt(evidence)

    def update_statuses(
        self,
        hypotheses: list[Hypothesis],
        critic_reports: list[CriticReport] | None = None,
    ) -> list[Hypothesis]:
        for hypothesis in hypotheses:
            previous_status = hypothesis.status
            if self._has_counterexample(hypothesis):
                hypothesis.status = HypothesisStatus.REFUTED
            elif self._is_proven(hypothesis):
                hypothesis.status = HypothesisStatus.PROVEN
            elif self._has_support(hypothesis):
                hypothesis.status = HypothesisStatus.SUPPORTED
            elif hypothesis.experiments:
                hypothesis.status = HypothesisStatus.TESTING

            if hypothesis.status != previous_status:
                hypothesis.updated_at = utc_now()

        self._deprecate_weaker_hypotheses(hypotheses, critic_reports or [])
        return hypotheses

    def compete(
        self,
        hypotheses: list[Hypothesis],
        *,
        round_index: int,
        critic_reports: list[CriticReport] | None = None,
    ) -> CompetitionRound:
        """Rank evidence-bearing candidates without treating the leader as truth."""
        reports = critic_reports or []
        deprecated_before = {
            hypothesis.id
            for hypothesis in hypotheses
            if hypothesis.status == HypothesisStatus.DEPRECATED
        }
        self.update_statuses(hypotheses, reports)

        def max_level(hypothesis: Hypothesis) -> VerificationLevel:
            return max(
                (result.level for result in hypothesis.verifier_results),
                default=VerificationLevel.UNCHECKED,
            )

        def blocking_count(hypothesis: Hypothesis) -> int:
            return sum(
                issue.blocking and issue.hypothesis_id in {None, hypothesis.id}
                for report in reports
                for issue in report.issues
            )

        status_priority = {
            HypothesisStatus.PROVEN: 5,
            HypothesisStatus.SUPPORTED: 4,
            HypothesisStatus.TESTING: 3,
            HypothesisStatus.PROPOSED: 2,
            HypothesisStatus.DEPRECATED: 1,
            HypothesisStatus.REFUTED: 0,
        }
        ranked = sorted(
            hypotheses,
            key=lambda hypothesis: (
                status_priority[hypothesis.status],
                obligation_coverage_key(hypothesis),
                int(max_level(hypothesis)),
                -blocking_count(hypothesis),
                self.effective_score(hypothesis),
                self.effective_evidence(hypothesis),
                hypothesis.id,
            ),
            reverse=True,
        )
        standings = [
            ArenaStanding(
                rank=index,
                hypothesis_id=hypothesis.id,
                status=hypothesis.status,
                effective_score=self.effective_score(hypothesis),
                effective_evidence=self.effective_evidence(hypothesis),
                adaptive_margin=self.adaptive_margin(hypothesis),
                max_verification_level=max_level(hypothesis),
                blocking_issue_count=blocking_count(hypothesis),
            )
            for index, hypothesis in enumerate(ranked, start=1)
        ]
        leader = next(
            (
                hypothesis.id
                for hypothesis in ranked
                if hypothesis.status
                not in {HypothesisStatus.REFUTED, HypothesisStatus.DEPRECATED}
            ),
            None,
        )
        deprecated_after = {
            hypothesis.id
            for hypothesis in hypotheses
            if hypothesis.status == HypothesisStatus.DEPRECATED
        }
        return CompetitionRound(
            round_index=round_index,
            leader_hypothesis_id=leader,
            standings=standings,
            deprecated_hypothesis_ids=sorted(deprecated_after - deprecated_before),
        )

    def _deprecate_weaker_hypotheses(
        self,
        hypotheses: list[Hypothesis],
        critic_reports: list[CriticReport],
    ) -> None:
        viable = [
            hypothesis
            for hypothesis in hypotheses
            if hypothesis.status not in {HypothesisStatus.REFUTED, HypothesisStatus.DEPRECATED}
        ]
        if len(viable) <= 1:
            return

        for weaker in viable:
            if weaker.status == HypothesisStatus.PROVEN:
                continue
            if weaker.evidence_count < self.min_evidence_for_deprecation:
                continue
            if len(weaker.score_history) < self.min_evidence_for_deprecation:
                continue

            stronger_candidates = [
                candidate
                for candidate in viable
                if candidate.id != weaker.id
                and candidate.status in {HypothesisStatus.SUPPORTED, HypothesisStatus.PROVEN}
                and candidate.evidence_count >= self.min_evidence_for_deprecation
                and len(candidate.score_history) >= self.min_evidence_for_deprecation
            ]
            if not stronger_candidates:
                continue

            stronger = max(
                stronger_candidates,
                key=lambda candidate: (
                    obligation_coverage_key(candidate),
                    self.effective_score(candidate),
                    self.effective_evidence(candidate),
                ),
            )
            score_gap = self.effective_score(stronger) - self.effective_score(weaker)
            if score_gap <= self.adaptive_margin(weaker):
                continue
            if self._has_blocking_critic_issue(stronger, critic_reports):
                continue

            weaker.status = HypothesisStatus.DEPRECATED
            weaker.updated_at = utc_now()

    def _has_counterexample(self, hypothesis: Hypothesis) -> bool:
        parsed_claim = parsed_claim_from_metadata(hypothesis.metadata)
        return any(
            is_any_trusted_counterexample(parsed_claim, experiment)
            for experiment in hypothesis.experiments
        )

    def _has_support(self, hypothesis: Hypothesis) -> bool:
        # For synthesis tasks a positive check may establish only one obligation (for example,
        # that listed function families satisfy an identity). The whole answer hypothesis is
        # supported only when the verifier confirms every declared obligation. Component-level
        # progress remains visible through obligation evidence and ranking.
        if hypothesis.proof_obligations:
            return any(result.supports_claim for result in hypothesis.verifier_results)
        return any(
            experiment.status in {ExperimentStatus.PASSED, ExperimentStatus.SYMBOLIC_SUPPORT}
            for experiment in hypothesis.experiments
        ) or any(result.supports_claim for result in hypothesis.verifier_results)

    def _is_proven(self, hypothesis: Hypothesis) -> bool:
        return any(
            result.level == VerificationLevel.FORMAL and result.proof_available
            for result in hypothesis.verifier_results
        )

    def _has_blocking_critic_issue(
        self,
        hypothesis: Hypothesis,
        critic_reports: list[CriticReport],
    ) -> bool:
        for report in critic_reports:
            for issue in report.issues:
                if issue.blocking and issue.hypothesis_id in {None, hypothesis.id}:
                    return True
        return False
