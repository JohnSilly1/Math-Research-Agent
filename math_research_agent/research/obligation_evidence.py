from __future__ import annotations

from collections.abc import Iterable

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    VerificationLevel,
)

_POSITIVE_EVIDENCE_STATUSES = {
    ExperimentStatus.PASSED,
    ExperimentStatus.SYMBOLIC_SUPPORT,
    ExperimentStatus.FORMAL_ACCEPTED,
}


def trusted_experiment_obligation_levels(
    experiment: ExperimentResult,
    *,
    declared_obligations: Iterable[str] | None = None,
) -> dict[str, VerificationLevel]:
    """Admit obligation evidence through one fail-closed trust boundary.

    Raw tool dictionaries are not authority.  An obligation level is trusted only when:

    * the experiment itself has a positive status;
    * the experiment does not explicitly disclaim claim support or carry a validated counterexample;
    * the obligation appears in ``verified_obligations``;
    * its declared level is a valid enum and does not exceed the experiment's own verification level.

    This prevents an ERROR/COUNTEREXAMPLE result, stale metadata, or a buggy tool payload from
    laundering an obligation to SYMBOLIC/FORMAL merely by writing a large integer into
    ``obligation_levels``.
    """

    if experiment.status not in _POSITIVE_EVIDENCE_STATUSES:
        return {}
    if experiment.output_data.get("claim_support") is False:
        return {}
    if experiment.output_data.get("candidate_counterexample_validated") is True:
        return {}
    if experiment.verification_level <= VerificationLevel.UNCHECKED:
        return {}

    verified_raw = experiment.output_data.get("verified_obligations", [])
    if not isinstance(verified_raw, list):
        return {}
    verified = {item for item in verified_raw if isinstance(item, str)}
    if declared_obligations is not None:
        verified &= {str(item) for item in declared_obligations}
    raw_levels = experiment.output_data.get("obligation_levels", {})
    if not isinstance(raw_levels, dict):
        return {}

    trusted: dict[str, VerificationLevel] = {}
    for obligation in verified:
        raw_level = raw_levels.get(obligation)
        try:
            level = VerificationLevel(int(raw_level))
        except (TypeError, ValueError):
            continue
        if level <= VerificationLevel.UNCHECKED:
            continue
        if level > experiment.verification_level:
            continue
        if level is VerificationLevel.FORMAL and experiment.status is not ExperimentStatus.FORMAL_ACCEPTED:
            continue
        trusted[obligation] = level
    return trusted


def obligation_levels(hypothesis: Hypothesis) -> dict[str, VerificationLevel]:
    """Return the strongest trustworthy evidence level for every declared obligation."""

    levels = {
        obligation: VerificationLevel.UNCHECKED
        for obligation in dict.fromkeys(hypothesis.proof_obligations)
    }
    for experiment in hypothesis.experiments:
        trusted = trusted_experiment_obligation_levels(
            experiment,
            declared_obligations=levels,
        )
        for obligation, level in trusted.items():
            levels[obligation] = max(levels[obligation], level)

    # Do not re-import verifier summaries as a second evidence source.  They are derived from the
    # same experiments and therefore add no independent authority; trusting both used to create a
    # circular promotion path if a stale verifier result survived after raw evidence changed.
    return levels


def obligation_coverage_key(hypothesis: Hypothesis) -> tuple[int, int, int, int]:
    """Rank candidates by proof progress, not by prose score or raw evidence count.

    For candidates of one problem the declared obligation set is normally identical. The tuple
    still uses a scaled ratio so it behaves sensibly if a legacy candidate omitted an obligation.
    A complete low-level answer outranks a partial high-level answer; among partial answers, the
    number and strength of closed obligations determine priority.
    """

    levels = obligation_levels(hypothesis)
    if not levels:
        return (0, 0, 0, 0)
    covered = [level for level in levels.values() if level > VerificationLevel.UNCHECKED]
    complete = int(len(covered) == len(levels))
    coverage_ratio_scaled = (10_000 * len(covered)) // len(levels)
    weakest_level = int(min(covered)) if complete and covered else 0
    total_strength = sum(int(level) for level in covered)
    return (complete, coverage_ratio_scaled, weakest_level, total_strength)
