from __future__ import annotations

import hashlib

from math_research_agent.core.schemas import (
    ExperimentStatus,
    Hypothesis,
    VerificationLevel,
    VerifierResult,
)
from math_research_agent.formal.tool import assemble_lean_source
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.research.claim_parser import parsed_claim_from_metadata
from math_research_agent.research.obligation_evidence import (
    trusted_experiment_obligation_levels,
)


class Verifier:
    def __init__(self, symbolic_proof_sufficient: bool = False) -> None:
        self.symbolic_proof_sufficient = symbolic_proof_sufficient

    def verify(self, hypothesis: Hypothesis) -> VerifierResult:
        experiment_ids = [experiment.id for experiment in hypothesis.experiments]
        parsed_claim = parsed_claim_from_metadata(hypothesis.metadata)
        required_obligations = set(hypothesis.proof_obligations)
        obligation_levels: dict[str, VerificationLevel] = {}
        for experiment in hypothesis.experiments:
            trusted = trusted_experiment_obligation_levels(
                experiment,
                declared_obligations=required_obligations or None,
            )
            for obligation, level in trusted.items():
                obligation_levels[obligation] = max(
                    level,
                    obligation_levels.get(obligation, VerificationLevel.UNCHECKED),
                )
        verified_obligations = set(obligation_levels)
        missing_obligations = sorted(required_obligations - verified_obligations)

        if any(
            is_any_trusted_counterexample(parsed_claim, experiment)
            for experiment in hypothesis.experiments
        ):
            return VerifierResult(
                id=f"V-{hypothesis.id}",
                hypothesis_id=hypothesis.id,
                level=VerificationLevel.SAMPLED_TESTS,
                supports_claim=False,
                proof_available=False,
                reason="A counterexample was found, so the hypothesis is refuted.",
                experiment_ids=experiment_ids,
                score_delta=-1.0,
            )

        formal_results = [
            experiment
            for experiment in hypothesis.experiments
            if self._is_lean_accepted_formal_result(experiment)
        ]
        if formal_results:
            return VerifierResult(
                id=f"V-{hypothesis.id}",
                hypothesis_id=hypothesis.id,
                level=VerificationLevel.FORMAL,
                supports_claim=True,
                proof_available=True,
                reason="Lean accepted the exact assembled theorem and proof term.",
                details={
                    "formal_result_ids": [result.id for result in formal_results],
                    "lean_source_sha256": [
                        result.formal_attempt.checker.source_sha256
                        for result in formal_results
                        if result.formal_attempt is not None
                    ],
                },
                experiment_ids=experiment_ids,
                score_delta=1.0,
            )

        if required_obligations:
            # With declared obligations, claim-level evidence must come through the same
            # obligation trust boundary used for coverage.  A merely positive experiment status
            # is not proof progress: buggy adapters can otherwise inflate the displayed level
            # even when their obligation payload was rejected as malformed/overclaimed.
            raw_evidence_level = max(
                obligation_levels.values(),
                default=VerificationLevel.UNCHECKED,
            )
            covered = all(
                obligation_levels.get(obligation, VerificationLevel.UNCHECKED)
                > VerificationLevel.UNCHECKED
                for obligation in required_obligations
            )
            if covered:
                claim_level = min(
                    obligation_levels[obligation] for obligation in required_obligations
                )
                reason = (
                    "Every declared proof obligation has evidence at or above "
                    f"{claim_level.name}; the weakest obligation determines the claim level."
                )
            else:
                claim_level = raw_evidence_level
                reason = (
                    "Evidence is partial; required obligations remain unverified: "
                    + ", ".join(missing_obligations)
                )
            score_by_level = {
                VerificationLevel.UNCHECKED: 0.0,
                VerificationLevel.LLM_ONLY: 0.0,
                VerificationLevel.SAMPLED_TESTS: 0.05,
                VerificationLevel.BOUNDED_EXHAUSTIVE: 0.10,
                VerificationLevel.SYMBOLIC: 0.20,
                VerificationLevel.FORMAL: 1.0,
            }
            return VerifierResult(
                id=f"V-{hypothesis.id}",
                hypothesis_id=hypothesis.id,
                level=claim_level,
                supports_claim=covered,
                proof_available=claim_level == VerificationLevel.FORMAL,
                reason=reason,
                details={
                    "required_obligations": sorted(required_obligations),
                    "verified_obligations": sorted(verified_obligations),
                    "missing_obligations": missing_obligations,
                    "obligation_levels": {
                        key: int(value) for key, value in sorted(obligation_levels.items())
                    },
                    "partial_evidence_level": int(raw_evidence_level),
                    "weakest_obligation_controls_level": True,
                },
                experiment_ids=experiment_ids,
                score_delta=score_by_level[claim_level] if covered else 0.0,
            )

        symbolic_results = [
            experiment
            for experiment in hypothesis.experiments
            if experiment.status == ExperimentStatus.SYMBOLIC_SUPPORT
            or (
                experiment.status == ExperimentStatus.PASSED
                and experiment.verification_level == VerificationLevel.SYMBOLIC
            )
        ]
        if symbolic_results:
            return VerifierResult(
                id=f"V-{hypothesis.id}",
                hypothesis_id=hypothesis.id,
                level=VerificationLevel.SYMBOLIC,
                supports_claim=not missing_obligations,
                proof_available=False,
                reason=(
                    "Symbolic evidence covers every required obligation; it is not a Lean-accepted formal proof."
                    if not missing_obligations
                    else "Symbolic evidence is partial; required obligations remain unverified: "
                    + ", ".join(missing_obligations)
                ),
                details={
                    "symbolic_result_ids": [result.id for result in symbolic_results],
                    "symbolic_proof_sufficient_requested": self.symbolic_proof_sufficient,
                    "formal_promotion_forbidden": True,
                    "required_obligations": sorted(required_obligations),
                    "verified_obligations": sorted(verified_obligations),
                    "missing_obligations": missing_obligations,
                },
                experiment_ids=experiment_ids,
                score_delta=0.20,
            )

        bounded_exhaustive_success = any(
            experiment.status == ExperimentStatus.PASSED
            and experiment.verification_level == VerificationLevel.BOUNDED_EXHAUSTIVE
            for experiment in hypothesis.experiments
        )
        if bounded_exhaustive_success:
            return VerifierResult(
                id=f"V-{hypothesis.id}",
                hypothesis_id=hypothesis.id,
                level=VerificationLevel.BOUNDED_EXHAUSTIVE,
                supports_claim=not missing_obligations,
                proof_available=False,
                reason=(
                    "The required obligations were exhausted only over an explicit finite domain."
                    if not missing_obligations
                    else "Finite-domain evidence is partial; missing obligations: "
                    + ", ".join(missing_obligations)
                ),
                details={
                    "required_obligations": sorted(required_obligations),
                    "verified_obligations": sorted(verified_obligations),
                    "missing_obligations": missing_obligations,
                },
                experiment_ids=experiment_ids,
                score_delta=0.10,
            )

        sampled_success = any(
            experiment.status == ExperimentStatus.PASSED
            and experiment.verification_level == VerificationLevel.SAMPLED_TESTS
            for experiment in hypothesis.experiments
        )
        if sampled_success:
            return VerifierResult(
                id=f"V-{hypothesis.id}",
                hypothesis_id=hypothesis.id,
                level=VerificationLevel.SAMPLED_TESTS,
                supports_claim=not missing_obligations,
                proof_available=False,
                reason=(
                    "Bounded tests cover the declared obligations but do not prove the unbounded claim."
                    if not missing_obligations
                    else "Bounded evidence is partial; missing obligations: "
                    + ", ".join(missing_obligations)
                ),
                details={
                    "required_obligations": sorted(required_obligations),
                    "verified_obligations": sorted(verified_obligations),
                    "missing_obligations": missing_obligations,
                },
                experiment_ids=experiment_ids,
                score_delta=0.05,
            )

        return VerifierResult(
            id=f"V-{hypothesis.id}",
            hypothesis_id=hypothesis.id,
            level=VerificationLevel.UNCHECKED,
            supports_claim=False,
            proof_available=False,
            reason="No successful verifier evidence is available.",
            experiment_ids=experiment_ids,
            score_delta=0.0,
        )

    @staticmethod
    def _is_lean_accepted_formal_result(experiment: object) -> bool:
        status = getattr(experiment, "status", None)
        level = getattr(experiment, "verification_level", None)
        attempt = getattr(experiment, "formal_attempt", None)
        if not (
            status == ExperimentStatus.FORMAL_ACCEPTED
            and level == VerificationLevel.FORMAL
            and attempt is not None
            and attempt.accepted_by_lean is True
            and attempt.checker.accepted is True
            and attempt.checker.return_code == 0
        ):
            return False
        reassembled = assemble_lean_source(
            attempt.translation.imports,
            attempt.translation.theorem_statement,
            attempt.candidate,
        )
        source_hash = hashlib.sha256(
            attempt.assembled_lean_source.encode("utf-8")
        ).hexdigest()
        return bool(
            reassembled == attempt.assembled_lean_source
            and source_hash == attempt.checker.source_sha256
        )
