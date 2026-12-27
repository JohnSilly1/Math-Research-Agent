from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from math_research_agent.core.schemas import Hypothesis, ProblemSpec, ProblemTaskKind
from math_research_agent.research.claim_parser import ClaimKind, ParsedClaim


SYNTHESIS_TASK_KINDS = {
    ProblemTaskKind.FIND_ALL,
    ProblemTaskKind.OPTIMIZE_MIN,
    ProblemTaskKind.OPTIMIZE_MAX,
    ProblemTaskKind.FUNCTIONAL_EQUATION,
    ProblemTaskKind.CLASSIFY,
}

# These tools consume structured answer candidates and their proof obligations.  Generic theorem
# tools consume ParsedClaim objects and therefore must not be scheduled for top-level synthesis
# candidates whose natural-language claim intentionally remains outside ClaimParser's grammar.
SYNTHESIS_REQUEST_ORDER = (
    "candidate_falsification",
    "candidate_symbolic_check",
)

GENERIC_REQUEST_ORDER = (
    "counterexample_search",
    "bounded_integer_testing",
    "symbolic_factorization",
    "algebra_solve",
    "inequality_rewrite",
    "formal_proof",
)


@dataclass(frozen=True, slots=True)
class ToolRoute:
    task_kind: ProblemTaskKind
    requested: tuple[str, ...]
    selected: tuple[str, ...]
    rejected_incompatible: tuple[str, ...]
    reason: str


def route_tools_for_problem(problem: ProblemSpec, requested: Iterable[str]) -> ToolRoute:
    return _route(
        task_kind=problem.task_kind,
        requires_concrete_answer=bool(
            problem.research_contract is not None
            and problem.research_contract.requires_concrete_answer
        ),
        requested=requested,
        registered=None,
        parsed_claim=None,
    )


def route_tools_for_hypothesis(
    hypothesis: Hypothesis,
    requested: Iterable[str],
    *,
    registered: set[str] | None = None,
    parsed_claim: ParsedClaim | None = None,
) -> ToolRoute:
    contract = hypothesis.metadata.get("research_contract")
    task_kind_raw = hypothesis.metadata.get("problem_task_kind")
    requires_concrete_answer = False
    if isinstance(contract, dict):
        task_kind_raw = contract.get("task_kind", task_kind_raw)
        requires_concrete_answer = contract.get("requires_concrete_answer") is True
    try:
        task_kind = ProblemTaskKind(str(task_kind_raw))
    except ValueError:
        task_kind = ProblemTaskKind.UNKNOWN
    return _route(
        task_kind=task_kind,
        requires_concrete_answer=requires_concrete_answer,
        requested=requested,
        registered=registered,
        parsed_claim=parsed_claim,
    )


def _route(
    *,
    task_kind: ProblemTaskKind,
    requires_concrete_answer: bool,
    requested: Iterable[str],
    registered: set[str] | None,
    parsed_claim: ParsedClaim | None,
) -> ToolRoute:
    deduplicated = tuple(dict.fromkeys(str(name) for name in requested if str(name).strip()))

    if requires_concrete_answer or task_kind in SYNTHESIS_TASK_KINDS:
        allowed = set(SYNTHESIS_REQUEST_ORDER)
        selected = [name for name in deduplicated if name in allowed]
        rejected = [name for name in deduplicated if name not in allowed]
        # Candidate falsification is the gatekeeper and symbolic checking is the only currently
        # implemented escalation path for synthesis contracts.  Add missing compatible steps in
        # deterministic order instead of trusting an LLM-authored tool list.
        for name in SYNTHESIS_REQUEST_ORDER:
            if name not in selected:
                selected.append(name)
        reason = "research_contract_requires_structured_candidate_tools"
    else:
        selected = list(deduplicated)
        rejected = []
        if not selected:
            selected = _generic_defaults(parsed_claim)
        reason = "typed_claim_route"

    if registered is not None:
        selected = [name for name in selected if name in registered]

    return ToolRoute(
        task_kind=task_kind,
        requested=deduplicated,
        selected=tuple(selected),
        rejected_incompatible=tuple(rejected),
        reason=reason,
    )


def _generic_defaults(parsed_claim: ParsedClaim | None) -> list[str]:
    if parsed_claim is None:
        return ["counterexample_search"]
    if parsed_claim.kind is ClaimKind.DIVISIBILITY:
        return [
            "counterexample_search",
            "bounded_integer_testing",
            "symbolic_factorization",
        ]
    if parsed_claim.kind is ClaimKind.POLYNOMIAL_EQUATION:
        return ["counterexample_search", "algebra_solve"]
    if parsed_claim.kind is ClaimKind.INEQUALITY:
        return ["counterexample_search", "inequality_rewrite"]
    if parsed_claim.kind is ClaimKind.PRIMALITY_UNIVERSAL:
        return ["counterexample_search"]
    return ["counterexample_search"]
