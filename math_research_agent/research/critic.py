from __future__ import annotations

from math_research_agent.core.schemas import (
    CriticIssue,
    CriticReport,
    CriticSeverity,
    ExperimentStatus,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.math_tools.counterexample_tool import (
    is_any_trusted_counterexample,
    validate_counterexample,
)
from math_research_agent.research.claim_parser import parsed_claim_from_metadata


class Critic:
    def review(
        self,
        state: TaskState,
        *,
        hypothesis_ids: set[str] | None = None,
        report_id: str | None = None,
    ) -> CriticReport:
        issues: list[CriticIssue] = []

        if not state.hypotheses:
            issues.append(
                CriticIssue(
                    id="CI-no-hypotheses",
                    severity=CriticSeverity.ERROR,
                    message="No hypotheses were generated.",
                    blocking=True,
                    suggested_fix="Generate at least one structured hypothesis.",
                )
            )

        selected_hypotheses = [
            hypothesis
            for hypothesis in state.hypotheses
            if hypothesis_ids is None or hypothesis.id in hypothesis_ids
        ]
        for hypothesis in selected_hypotheses:
            parsed_claim = parsed_claim_from_metadata(hypothesis.metadata)
            candidate_refuted = any(
                is_any_trusted_counterexample(parsed_claim, experiment)
                for experiment in hypothesis.experiments
            )
            if candidate_refuted:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-candidate-refuted",
                        severity=CriticSeverity.INFO,
                        message=(
                            "This answer candidate was decisively refuted and is excluded from "
                            "the viable synthesis frontier."
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=False,
                        suggested_fix=(
                            "Retain the counterexample as negative knowledge; do not spend more "
                            "verification or prose-revision budget on this candidate."
                        ),
                    )
                )
                continue
            max_level = self._max_verification_level(hypothesis.verifier_results)
            has_counterexample_search = any(
                experiment.tool_name == "counterexample_search"
                for experiment in hypothesis.experiments
            )
            has_successful_counterexample_search = any(
                experiment.tool_name == "counterexample_search"
                and experiment.status
                in {ExperimentStatus.PASSED, ExperimentStatus.COUNTEREXAMPLE_FOUND}
                for experiment in hypothesis.experiments
            )
            applicable_experiments = [
                experiment
                for experiment in hypothesis.experiments
                if experiment.status
                not in {
                    ExperimentStatus.SKIPPED,
                    ExperimentStatus.UNSUPPORTED,
                    ExperimentStatus.ERROR,
                }
            ]
            has_sampled_success = any(
                experiment.status == ExperimentStatus.PASSED
                and experiment.verification_level == VerificationLevel.SAMPLED_TESTS
                for experiment in hypothesis.experiments
            )
            all_experiments_unusable = bool(hypothesis.experiments) and not applicable_experiments
            contract = hypothesis.metadata.get("research_contract")
            requires_candidate = bool(
                isinstance(contract, dict)
                and contract.get("requires_concrete_answer") is True
            )
            if requires_candidate and (
                hypothesis.metadata.get("candidate_executable") is not True
                or not (hypothesis.candidate_answer or "").strip()
            ):
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-no-executable-candidate",
                        severity=CriticSeverity.ERROR,
                        message=(
                            "The synthesis task has no concrete executable answer candidate; "
                            "the question itself is not a hypothesis."
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix=(
                            "Generate an explicit set, formula, extremal value, classification, "
                            "or function family before running verification."
                        ),
                    )
                )
            if not hypothesis.experiments:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-zero-evidence",
                        severity=CriticSeverity.ERROR,
                        message="No experiment produced evidence for this hypothesis.",
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix="Route the candidate to an executable deterministic adapter.",
                    )
                )

            missing_obligations: set[str] = set()
            for result in hypothesis.verifier_results:
                values = result.details.get("missing_obligations", [])
                if isinstance(values, list):
                    missing_obligations.update(str(value) for value in values)
            if missing_obligations:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-missing-obligations",
                        severity=CriticSeverity.ERROR,
                        message=(
                            "Candidate evidence is partial; these required obligations remain "
                            "unverified: " + ", ".join(sorted(missing_obligations))
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix="Generate or verify the missing proof obligations explicitly.",
                    )
                )

            if all_experiments_unusable:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-no-applicable-evidence",
                        severity=CriticSeverity.ERROR,
                        message=(
                            "All experiments were skipped, unsupported, or runtime errors; "
                            "no applicable evidence checked the hypothesis."
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix="Route the hypothesis to an applicable deterministic tool.",
                    )
                )

            is_universal = (
                parsed_claim is not None
                and parsed_claim.quantifier.value == "for_all"
            ) or self._is_universal_claim(hypothesis.claim)

            if is_universal and not has_counterexample_search:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-no-counterexample-search",
                        severity=CriticSeverity.WARNING,
                        message="No counterexample search was run for this hypothesis.",
                        hypothesis_id=hypothesis.id,
                        blocking=False,
                        suggested_fix=(
                            "Run a bounded counterexample search before reporting support."
                        ),
                    )
                )
            elif is_universal and not has_successful_counterexample_search:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-counterexample-search-not-successful",
                        severity=CriticSeverity.ERROR,
                        message=(
                            "Counterexample search was requested for a universal claim but "
                            "did not run successfully."
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix=(
                            "Report the counterexample search as skipped/unsupported/error, "
                            "not as no counterexample found."
                        ),
                    )
                )

            if has_sampled_success and max_level <= VerificationLevel.SAMPLED_TESTS:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-sampled-only",
                        severity=CriticSeverity.ERROR,
                        message=(
                            "Only sampled evidence is available; it must not be presented as proof."
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix=(
                            "Add symbolic or formal verification, or downgrade the final claim."
                        ),
                    )
                )

            for experiment in hypothesis.experiments:
                if parsed_claim is not None:
                    experiment_claim = experiment.output_data.get("parsed_claim")
                    if isinstance(experiment_claim, dict):
                        normalized = experiment_claim.get("normalized_claim")
                        if normalized != parsed_claim.normalized_claim:
                            issues.append(
                                CriticIssue(
                                    id=f"CI-{experiment.id}-claim-mismatch",
                                    severity=CriticSeverity.ERROR,
                                    message=(
                                        "Tool output refers to a different normalized claim "
                                        "than the hypothesis."
                                    ),
                                    hypothesis_id=hypothesis.id,
                                    blocking=True,
                                    suggested_fix=(
                                        "Rerun the tool with the hypothesis parsed claim."
                                    ),
                                )
                            )
                    if (
                        experiment.counterexample is not None
                        and experiment.output_data.get("candidate_counterexample_validated") is not True
                        and not validate_counterexample(
                            parsed_claim,
                            experiment.counterexample,
                        )
                    ):
                        issues.append(
                            CriticIssue(
                                id=f"CI-{experiment.id}-invalid-counterexample",
                                severity=CriticSeverity.ERROR,
                                message=(
                                    "Counterexample does not satisfy the premise or does "
                                    "not violate the conclusion."
                                ),
                                hypothesis_id=hypothesis.id,
                                blocking=True,
                                suggested_fix="Reject the counterexample and rerun validation.",
                            )
                        )

            if "/" in hypothesis.claim or "divide by" in hypothesis.claim.lower():
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-division-risk",
                        severity=CriticSeverity.WARNING,
                        message=(
                            "The claim may involve division; denominator zero cases need checking."
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix="State and verify nonzero denominator assumptions.",
                    )
                )

            requested_proof = (
                state.problem_spec is not None and state.problem_spec.requested_output == "proof"
            )
            if requested_proof and max_level == VerificationLevel.SYMBOLIC:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-no-formal-proof",
                        severity=CriticSeverity.INFO,
                        message=(
                            "The best verification is symbolic support, not a machine-checkable "
                            "formal proof."
                        ),
                        hypothesis_id=hypothesis.id,
                        blocking=False,
                        suggested_fix=(
                            "Integrate a formal checker later if formal proof is required."
                        ),
                    )
                )
            elif requested_proof and max_level < VerificationLevel.SYMBOLIC:
                issues.append(
                    CriticIssue(
                        id=f"CI-{hypothesis.id}-weak-verification",
                        severity=CriticSeverity.ERROR,
                        message="The verifier level is too weak for a proof-style final claim.",
                        hypothesis_id=hypothesis.id,
                        blocking=True,
                        suggested_fix="Avoid proof wording and add stronger verification.",
                    )
                )

            if state.problem_spec is not None and state.problem_spec.requested_output == "solution":
                solution_results = [
                    experiment
                    for experiment in hypothesis.experiments
                    if experiment.tool_name == "algebra_solve"
                ]
                has_solutions = any(
                    experiment.status == ExperimentStatus.PASSED
                    and bool(experiment.output_data.get("solutions"))
                    for experiment in solution_results
                )
                if not has_solutions:
                    issues.append(
                        CriticIssue(
                            id=f"CI-{hypothesis.id}-no-equation-solutions",
                            severity=CriticSeverity.ERROR,
                            message="Equation solving task did not produce verified solutions.",
                            hypothesis_id=hypothesis.id,
                            blocking=True,
                            suggested_fix="Use an applicable algebra solver and verify roots.",
                        )
                    )

        summary = (
            "No blocking critic issues found."
            if not any(issue.blocking for issue in issues)
            else "Blocking critic issues require caution in the final report."
        )
        return CriticReport(id=report_id or "C1", issues=issues, summary=summary)

    def _max_verification_level(self, verifier_results: object) -> VerificationLevel:
        levels = [
            result.level
            for result in verifier_results
            if hasattr(result, "level") and isinstance(result.level, VerificationLevel)
        ]
        return max(levels, default=VerificationLevel.UNCHECKED)

    def _is_universal_claim(self, claim: str) -> bool:
        normalized = claim.lower()
        return any(
            phrase in normalized
            for phrase in ("for every", "for all", "all odd", " all ", "every ")
        )
