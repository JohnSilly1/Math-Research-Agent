from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable

import sympy as sp

from math_research_agent.core.schemas import VerificationLevel
from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.protocols import ProofSearchEnvironment
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


class StressStatus(StrEnum):
    PASSED = "passed"
    REFUTED = "refuted"
    KNOWN_REJECTED = "known_rejected"
    UNSUPPORTED = "unsupported"
    INDEPENDENT_PROOF_FAILED = "independent_proof_failed"
    WEAKENED = "weakened"


@dataclass(frozen=True, slots=True)
class WeakenedLemma:
    statement: str
    reason: str
    verification_level: VerificationLevel
    certificate: dict[str, Any]
    search_result: SearchResult


@dataclass(slots=True)
class StressReport:
    status: StressStatus
    passed: bool
    statement: str
    reason: str
    counterexample: dict[str, Any] | None = None
    refutation_result: SearchResult | None = None
    independent_result: SearchResult | None = None
    certificate: dict[str, Any] = field(default_factory=dict)
    weakened_candidates: list[WeakenedLemma] = field(default_factory=list)
    consistency_ok: bool = True


EnvironmentResolver = Callable[[str], ProofSearchEnvironment | None]


class LemmaStressTester:
    """Adversarial admission gate for invented lemmas.

    A candidate is admitted only when an independent deterministic environment proves it.
    Refutation search runs first so false over-generalizations are rejected cheaply. Failure to
    find a counterexample is never treated as a proof.
    """

    def __init__(
        self,
        *,
        proof_resolver: EnvironmentResolver,
        refutation_resolver: EnvironmentResolver | None = None,
        library: PersonalMathlib | None = None,
        refutation_limits: SearchLimits | None = None,
        proof_limits: SearchLimits | None = None,
        max_weakenings: int = 4,
    ) -> None:
        self.proof_resolver = proof_resolver
        self.refutation_resolver = refutation_resolver
        self.library = library
        self.refutation_limits = refutation_limits or SearchLimits(
            max_iterations=50,
            timeout_seconds=5.0,
            max_actions_per_node=12,
        )
        self.proof_limits = proof_limits or SearchLimits(
            max_iterations=64,
            timeout_seconds=5.0,
            max_actions_per_node=16,
        )
        self.max_weakenings = max(0, max_weakenings)

    def stress(self, statement: str) -> StressReport:
        known = self.library.known_lemma_rejection(statement) if self.library is not None else None
        if known is not None:
            return StressReport(
                status=StressStatus.KNOWN_REJECTED,
                passed=False,
                statement=statement,
                reason=f"PersonalMathlib already contains a verified rejection: {known['reason']}",
                counterexample=(known.get("counterexample") or None),
                consistency_ok=False,
            )

        refutation_result: SearchResult | None = None
        if self.refutation_resolver is not None:
            refutation_environment = self.refutation_resolver(statement)
            if refutation_environment is not None:
                refutation_result = ProofMCTS(
                    refutation_environment,
                    self.refutation_limits,
                ).search()
                if refutation_result.outcome == SearchOutcome.REFUTED:
                    counterexample = _counterexample_from_result(refutation_result)
                    weakened = self._weaken(statement, counterexample)
                    reason = "Adversarial refutation search found a validated counterexample."
                    if self.library is not None:
                        self.library.record_lemma_rejection(
                            statement=statement,
                            reason=reason,
                            counterexample=counterexample,
                        )
                    return StressReport(
                        status=(StressStatus.WEAKENED if weakened else StressStatus.REFUTED),
                        passed=False,
                        statement=statement,
                        reason=reason,
                        counterexample=counterexample,
                        refutation_result=refutation_result,
                        weakened_candidates=weakened,
                    )

        environment = self.proof_resolver(statement)
        if environment is None:
            return StressReport(
                status=StressStatus.UNSUPPORTED,
                passed=False,
                statement=statement,
                reason="No independent deterministic proof environment supports the candidate.",
                refutation_result=refutation_result,
            )
        independent = ProofMCTS(environment, self.proof_limits).search()
        certificate = independent.best_path[-1].certificate if independent.best_path else {}
        if independent.outcome != SearchOutcome.PROVED:
            return StressReport(
                status=StressStatus.INDEPENDENT_PROOF_FAILED,
                passed=False,
                statement=statement,
                reason=(
                    "The candidate was not admitted because minimal-context independent proof "
                    f"ended with {independent.outcome.value}."
                ),
                refutation_result=refutation_result,
                independent_result=independent,
                certificate=dict(certificate),
            )
        return StressReport(
            status=StressStatus.PASSED,
            passed=True,
            statement=statement,
            reason=(
                "The candidate survived adversarial refutation and was proved independently "
                "without task-local hidden premises."
            ),
            refutation_result=refutation_result,
            independent_result=independent,
            certificate=dict(certificate),
        )

    def _weaken(
        self,
        statement: str,
        counterexample: dict[str, Any] | None,
    ) -> list[WeakenedLemma]:
        if self.max_weakenings == 0:
            return []
        parsed = ClaimParser().parse(statement)
        if (
            parsed.kind != ClaimKind.DIVISIBILITY
            or parsed.expression is None
            or parsed.modulus is None
            or not parsed.variables
        ):
            return []
        modulus = abs(parsed.modulus)
        variable = parsed.variables[0]
        divisors = [
            divisor
            for divisor in range(2, modulus)
            if modulus % divisor == 0
        ]
        # Stronger weakenings (larger divisors) are attempted first.
        divisors.sort(reverse=True)
        results: list[WeakenedLemma] = []
        for divisor in divisors:
            candidate = (
                f"{parsed.expression} is divisible by {divisor} "
                f"for every integer {variable}"
            )
            environment = self.proof_resolver(candidate)
            if environment is None:
                continue
            search = ProofMCTS(environment, self.proof_limits).search()
            if search.outcome != SearchOutcome.PROVED or not search.best_path:
                continue
            results.append(
                WeakenedLemma(
                    statement=candidate,
                    reason=(
                        f"The original modulus {modulus} was refuted; divisor {divisor} is the "
                        "strongest tested universal weakening admitted independently."
                    ),
                    verification_level=VerificationLevel.SYMBOLIC,
                    certificate=dict(search.best_path[-1].certificate),
                    search_result=search,
                )
            )
            if len(results) >= self.max_weakenings:
                break
        return _keep_maximal_divisibility_weakenings(results)


def _counterexample_from_result(result: SearchResult) -> dict[str, Any] | None:
    for edge in reversed(result.best_path):
        candidate = edge.certificate.get("counterexample")
        if isinstance(candidate, dict):
            return dict(candidate)
    return None


def _keep_maximal_divisibility_weakenings(items: list[WeakenedLemma]) -> list[WeakenedLemma]:
    """Drop a weakening implied by another returned modulus when both are parseable."""
    parsed: list[tuple[WeakenedLemma, int]] = []
    for item in items:
        claim = ClaimParser().parse(item.statement)
        if claim.kind == ClaimKind.DIVISIBILITY and claim.modulus is not None:
            parsed.append((item, abs(claim.modulus)))
    kept: list[WeakenedLemma] = []
    for item, modulus in parsed:
        if any(other_modulus != modulus and other_modulus % modulus == 0 for _, other_modulus in parsed):
            continue
        kept.append(item)
    return kept
