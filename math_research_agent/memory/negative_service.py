from __future__ import annotations

import hashlib
import re
from typing import Protocol

from math_research_agent.core.schemas import (
    CriticIssue,
    ExperimentStatus,
    FailurePattern,
    FailurePatternMatch,
    Hypothesis,
    HypothesisStatus,
    ProblemSpec,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.memory.protocols import NegativeKnowledgeMemory
from math_research_agent.memory.schemas import FailurePatternQuery
from math_research_agent.research.claim_parser import ClaimParser, parsed_claim_from_metadata


class FailureGeneralizer(Protocol):
    def generalize(
        self,
        *,
        claim_kind: str,
        critic_issue_type: str,
        failure_mode: str,
        attempted_strategy: str,
        why_it_failed: str,
    ) -> str:
        """Return reusable guidance without assigning truth to a new claim."""


class RuleBasedFailureGeneralizer:
    _guidance = {
        "universal_from_sample": (
            "Do not infer a universal result from samples; prefer residue classes, "
            "symbolic identities, or a Lean-checked proof."
        ),
        "counterexample_search_not_successful": (
            "Repair or replace the falsification tool before spending on stronger proof stages."
        ),
        "no_applicable_evidence": (
            "Choose a route supported by the typed claim kind and registered deterministic tools."
        ),
        "counterexample_gatekeeper_rejected": (
            "Reject the candidate and require premise/conclusion validation before refutation."
        ),
        "claim_tool_mismatch": (
            "Reparse the exact claim and rerun tools only against the matching normalized claim."
        ),
        "missing_domain_assumption": (
            "State and verify domain restrictions, especially nonzero denominators, before reuse."
        ),
        "insufficient_verification_level": (
            "Use a stronger applicable verifier or downgrade the claim wording; never relabel evidence."
        ),
        "formal_candidate_rejected": (
            "Keep any independent symbolic support, but revise the Lean translation or proof term."
        ),
        "tool_execution_error": (
            "Treat the tool failure as structured ERROR and try an independent applicable route."
        ),
        "validated_counterexample": (
            "Prioritize early falsification for similar universal claims before expensive proof search."
        ),
        "evidence_adjusted_outcompeted": (
            "Keep the route as an exploration option only when new evidence can distinguish it."
        ),
    }

    def generalize(
        self,
        *,
        claim_kind: str,
        critic_issue_type: str,
        failure_mode: str,
        attempted_strategy: str,
        why_it_failed: str,
    ) -> str:
        guidance = self._guidance.get(critic_issue_type)
        if guidance is not None:
            return guidance
        return (
            f"For structurally similar {claim_kind} claims, avoid repeating the route "
            f"'{attempted_strategy}' unchanged when the same {failure_mode} signal appears."
        )


class NegativeKnowledgeService:
    """Turns critic/tool outcomes into reusable anti-patterns and recalls them as priors."""

    def __init__(
        self,
        memory: NegativeKnowledgeMemory,
        *,
        top_k: int = 5,
        candidate_limit: int = 500,
        min_similarity: float = 0.0,
        generalizer: FailureGeneralizer | None = None,
        claim_parser: ClaimParser | None = None,
    ) -> None:
        self.memory = memory
        self.top_k = top_k
        self.candidate_limit = candidate_limit
        self.min_similarity = min_similarity
        self.generalizer = generalizer or RuleBasedFailureGeneralizer()
        self.claim_parser = claim_parser or ClaimParser()

    def recall(self, problem: ProblemSpec) -> list[FailurePatternMatch]:
        parsed = self.claim_parser.parse(problem.target_claim)
        return self.memory.search_failures(
            FailurePatternQuery(
                text="\n".join([problem.original_text, problem.target_claim]),
                domain=problem.domain,
                claim_kinds=[parsed.kind.value],
                top_k=self.top_k,
                candidate_limit=self.candidate_limit,
                min_similarity=self.min_similarity,
            )
        )

    def remember_failures(self, state: TaskState) -> list[str]:
        if state.problem_spec is None:
            return []
        candidates: dict[str, FailurePattern] = {}
        hypotheses = {hypothesis.id: hypothesis for hypothesis in state.hypotheses}

        for report in state.critic_reports:
            for issue in report.issues:
                if not issue.blocking or issue.hypothesis_id is None:
                    continue
                hypothesis = hypotheses.get(issue.hypothesis_id)
                if hypothesis is None:
                    continue
                pattern = self._from_critic_issue(state, hypothesis, issue)
                candidates[pattern.id] = pattern

        for hypothesis in state.hypotheses:
            for experiment in hypothesis.experiments:
                if experiment.status == ExperimentStatus.ERROR:
                    pattern = self._pattern(
                        state,
                        hypothesis,
                        critic_issue_type="tool_execution_error",
                        failure_mode="tool_execution_error",
                        why_it_failed=experiment.error or experiment.notes or "Tool error.",
                        metadata={"experiment_id": experiment.id, "tool_name": experiment.tool_name},
                    )
                    candidates[pattern.id] = pattern
                elif experiment.status == ExperimentStatus.FORMAL_REJECTED:
                    pattern = self._pattern(
                        state,
                        hypothesis,
                        critic_issue_type="formal_candidate_rejected",
                        failure_mode="lean_rejected_candidate",
                        why_it_failed=experiment.notes or "Lean rejected the proof candidate.",
                        metadata={"experiment_id": experiment.id, "tool_name": experiment.tool_name},
                    )
                    candidates[pattern.id] = pattern
                else:
                    parsed = parsed_claim_from_metadata(hypothesis.metadata)
                    if is_any_trusted_counterexample(parsed, experiment):
                        pattern = self._pattern(
                            state,
                            hypothesis,
                            critic_issue_type="validated_counterexample",
                            failure_mode="claim_refuted_by_counterexample",
                            why_it_failed=(
                                "A gatekeeper-validated counterexample violated the universal claim."
                            ),
                            metadata={
                                "experiment_id": experiment.id,
                                "counterexample": experiment.counterexample,
                            },
                        )
                        candidates[pattern.id] = pattern

            if hypothesis.status == HypothesisStatus.DEPRECATED:
                pattern = self._pattern(
                    state,
                    hypothesis,
                    critic_issue_type="evidence_adjusted_outcompeted",
                    failure_mode="evidence_adjusted_outcompeted",
                    why_it_failed=(
                        "The route was deprecated only after another candidate exceeded its "
                        "evidence-adjusted score and adaptive margin."
                    ),
                    metadata={"status": hypothesis.status.value},
                )
                candidates[pattern.id] = pattern

        patterns = list(candidates.values())
        if not patterns:
            return []
        remember_many = getattr(self.memory, "remember_failures", None)
        if callable(remember_many):
            return list(remember_many(patterns))
        return [self.memory.remember_failure(pattern) for pattern in patterns]

    def _from_critic_issue(
        self,
        state: TaskState,
        hypothesis: Hypothesis,
        issue: CriticIssue,
    ) -> FailurePattern:
        issue_type, failure_mode = self._classify_issue(issue)
        return self._pattern(
            state,
            hypothesis,
            critic_issue_type=issue_type,
            failure_mode=failure_mode,
            why_it_failed=issue.message,
            metadata={"critic_issue_id": issue.id, "suggested_fix": issue.suggested_fix},
        )

    def _pattern(
        self,
        state: TaskState,
        hypothesis: Hypothesis,
        *,
        critic_issue_type: str,
        failure_mode: str,
        why_it_failed: str,
        metadata: dict[str, object],
    ) -> FailurePattern:
        parsed = parsed_claim_from_metadata(hypothesis.metadata)
        claim_kind = parsed.kind.value if parsed is not None else "unknown"
        attempted_strategy = (
            hypothesis.proposed_proof_route.strip() or "unspecified research route"
        )
        guidance = self.generalizer.generalize(
            claim_kind=claim_kind,
            critic_issue_type=critic_issue_type,
            failure_mode=failure_mode,
            attempted_strategy=attempted_strategy,
            why_it_failed=why_it_failed,
        )
        fingerprint = "|".join(
            [
                state.problem_spec.domain.value,
                claim_kind,
                attempted_strategy,
                failure_mode,
                critic_issue_type,
                why_it_failed,
            ]
        )
        pattern_id = "FP-" + hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:24]
        tools = list(dict.fromkeys(hypothesis.tests_to_run))
        return FailurePattern(
            id=pattern_id,
            claim_kind=claim_kind,
            domain=state.problem_spec.domain,
            attempted_strategy=attempted_strategy,
            failure_mode=failure_mode,
            critic_issue_type=critic_issue_type,
            tools_tried=tools,
            why_it_failed=why_it_failed,
            avoidance_guidance=guidance,
            source_hypothesis_id=hypothesis.id,
            tags=[state.problem_spec.domain.value, claim_kind, critic_issue_type, *tools],
            metadata={
                **metadata,
                "source_claim": hypothesis.claim,
                "negative_memory_is_evidence": False,
            },
        )

    @staticmethod
    def _classify_issue(issue: CriticIssue) -> tuple[str, str]:
        text = f"{issue.id} {issue.message}".lower()
        rules = [
            ("sampled-only", "universal_from_sample", "insufficient_universal_justification"),
            (
                "counterexample-search-not-successful",
                "counterexample_search_not_successful",
                "falsification_stage_failed",
            ),
            ("no-applicable-evidence", "no_applicable_evidence", "tool_route_inapplicable"),
            ("invalid-counterexample", "counterexample_gatekeeper_rejected", "invalid_counterexample"),
            ("claim-mismatch", "claim_tool_mismatch", "wrong_claim_checked"),
            ("division-risk", "missing_domain_assumption", "wrong_or_incomplete_domain"),
            ("weak-verification", "insufficient_verification_level", "verification_too_weak"),
            ("no-equation-solutions", "no_applicable_evidence", "solver_produced_no_verified_result"),
        ]
        for marker, issue_type, failure_mode in rules:
            if marker in text:
                return issue_type, failure_mode
        normalized = re.sub(r"[^a-z0-9]+", "_", issue.id.lower()).strip("_")
        return normalized or "critic_blocking_issue", "critic_blocking_issue"
