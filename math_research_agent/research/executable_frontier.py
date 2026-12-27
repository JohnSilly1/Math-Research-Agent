from __future__ import annotations

from dataclasses import dataclass

from math_research_agent.core.schemas import ExperimentStatus, Hypothesis, HypothesisStatus
from math_research_agent.research.claim_parser import parsed_claim_from_metadata
from math_research_agent.research.tool_routing import route_tools_for_hypothesis

_TOOL_TO_REQUEST = {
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

_POSITIVE_STATUSES = {
    ExperimentStatus.PASSED,
    ExperimentStatus.SYMBOLIC_SUPPORT,
    ExperimentStatus.FORMAL_ACCEPTED,
}
_TRANSIENT_FAILURE_STATUSES = {
    ExperimentStatus.FAILED,
    ExperimentStatus.ERROR,
}
_TERMINAL_UNSUPPORTED_STATUSES = {
    ExperimentStatus.UNSUPPORTED,
    ExperimentStatus.SKIPPED,
}


@dataclass(frozen=True, slots=True)
class FrontierStatus:
    saturated: bool
    reason: str
    pending_by_hypothesis: dict[str, tuple[str, ...]]
    attempted_by_hypothesis: dict[str, tuple[str, ...]]


def attempted_requests(hypothesis: Hypothesis) -> set[str]:
    attempted: set[str] = set()
    for experiment in hypothesis.experiments:
        request_name = experiment.input_data.get("request_name")
        if isinstance(request_name, str) and request_name:
            attempted.add(request_name)
            continue
        mapped = _TOOL_TO_REQUEST.get(experiment.tool_name)
        if mapped is not None:
            attempted.add(mapped)
    return attempted


def pending_requests(hypothesis: Hypothesis) -> tuple[str, ...]:
    parsed = parsed_claim_from_metadata(hypothesis.metadata)
    route = route_tools_for_hypothesis(
        hypothesis,
        hypothesis.tests_to_run,
        parsed_claim=parsed,
    )
    attempted = attempted_requests(hypothesis)
    return tuple(request for request in route.selected if request not in attempted)


def evaluate_synthesis_frontier(hypotheses: list[Hypothesis]) -> FrontierStatus:
    """Evaluate whether the current *viable* typed-candidate frontier is exhausted.

    Refuted candidates are terminal negative knowledge, not a reason to rewrite every surviving
    candidate.  A revision is useful only when all candidates are refuted, a viable candidate is
    non-executable, a compatible action remains, or a transient execution failure occurred.
    """

    if not hypotheses:
        return FrontierStatus(False, "no_hypotheses", {}, {})

    pending_map: dict[str, tuple[str, ...]] = {}
    attempted_map: dict[str, tuple[str, ...]] = {}
    viable = [
        hypothesis
        for hypothesis in hypotheses
        if hypothesis.status not in {HypothesisStatus.REFUTED, HypothesisStatus.DEPRECATED}
    ]
    refuted = [
        hypothesis
        for hypothesis in hypotheses
        if hypothesis.status is HypothesisStatus.REFUTED
    ]

    if not viable:
        reason = "all_candidates_refuted" if refuted else "no_viable_candidates"
        return FrontierStatus(False, reason, pending_map, attempted_map)

    saw_stable_candidate = False
    saw_terminal_unsupported_candidate = False
    for hypothesis in viable:
        if hypothesis.metadata.get("candidate_executable") is not True:
            return FrontierStatus(False, "non_executable_candidate", pending_map, attempted_map)

        attempted = tuple(sorted(attempted_requests(hypothesis)))
        pending = pending_requests(hypothesis)
        attempted_map[hypothesis.id] = attempted
        pending_map[hypothesis.id] = pending

        if pending:
            return FrontierStatus(False, "pending_typed_actions", pending_map, attempted_map)

        statuses = {experiment.status for experiment in hypothesis.experiments}
        if statuses & _TRANSIENT_FAILURE_STATUSES:
            return FrontierStatus(False, "candidate_has_transient_failure", pending_map, attempted_map)
        if statuses & _POSITIVE_STATUSES:
            saw_stable_candidate = True
        elif statuses and statuses.issubset(_TERMINAL_UNSUPPORTED_STATUSES):
            saw_terminal_unsupported_candidate = True
        else:
            return FrontierStatus(
                False,
                "candidate_has_no_positive_evidence",
                pending_map,
                attempted_map,
            )

    if not saw_stable_candidate and saw_terminal_unsupported_candidate:
        return FrontierStatus(
            True,
            "no_compatible_verifier_adapter_for_typed_candidates",
            pending_map,
            attempted_map,
        )
    if not saw_stable_candidate:
        return FrontierStatus(False, "no_stable_candidate", pending_map, attempted_map)
    return FrontierStatus(
        True,
        "all_viable_semantic_candidates_have_positive_evidence_and_no_pending_typed_actions",
        pending_map,
        attempted_map,
    )
