from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Iterable, Protocol

from pydantic import Field

from math_research_agent.core.schemas import StrictBaseModel, VerificationLevel
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.sync import run_sync
from math_research_agent.proof_search.personal_mathlib import PersonalLemma, PersonalMathlib
from math_research_agent.proof_search.stress import LemmaStressTester, StressReport, StressStatus
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser, ParsedClaim


class FrontierDirection(StrEnum):
    WEAKEN_PREMISE = "weaken_premise"
    STRENGTHEN_CONCLUSION = "strengthen_conclusion"
    GENERALIZE_DOMAIN = "generalize_domain"
    STRUCTURAL_NEIGHBOR = "structural_neighbor"


class FrontierRelation(StrEnum):
    CERTIFIED_STRENGTHENING = "certified_strengthening"
    CERTIFIED_GENERALIZATION = "certified_generalization"
    HEURISTIC_NEIGHBOR = "heuristic_neighbor"
    UNVERIFIED = "unverified"


class FrontierStatus(StrEnum):
    ADMITTED = "admitted"
    REFUTED = "refuted"
    WEAKENED = "weakened"
    SURVIVED_NOT_PROVED = "survived_not_proved"
    UNSUPPORTED = "unsupported"
    KNOWN_REJECTED = "known_rejected"
    INVALID_RELATION = "invalid_relation"
    ERROR = "error"


class FrontierCandidateProposal(StrictBaseModel):
    statement: str = Field(min_length=1, max_length=20_000)
    direction: FrontierDirection
    rationale: str = Field(min_length=1, max_length=8_000)
    claimed_relation: str = Field(default="", max_length=1_000)


class FrontierCandidateBatch(StrictBaseModel):
    candidates: list[FrontierCandidateProposal] = Field(default_factory=list, max_length=32)


@dataclass(frozen=True, slots=True)
class FrontierCandidate:
    id: str
    parent_lemma_key: str
    parent_statement: str
    statement: str
    direction: FrontierDirection
    rationale: str
    relation: FrontierRelation
    relation_reason: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FrontierAttempt:
    candidate: FrontierCandidate
    status: FrontierStatus
    reason: str
    stress_report: StressReport | None = None
    admitted_lemma: PersonalLemma | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        stress = self.stress_report
        return {
            "candidate": {
                "id": self.candidate.id,
                "parent_lemma_key": self.candidate.parent_lemma_key,
                "parent_statement": self.candidate.parent_statement,
                "statement": self.candidate.statement,
                "direction": self.candidate.direction.value,
                "rationale": self.candidate.rationale,
                "relation": self.candidate.relation.value,
                "relation_reason": self.candidate.relation_reason,
                "source": self.candidate.source,
                "metadata": self.candidate.metadata,
            },
            "status": self.status.value,
            "reason": self.reason,
            "stress": (
                {
                    "status": stress.status.value,
                    "passed": stress.passed,
                    "reason": stress.reason,
                    "counterexample": stress.counterexample,
                    "certificate": stress.certificate,
                    "weakened_candidates": [
                        {
                            "statement": item.statement,
                            "reason": item.reason,
                            "verification_level": int(item.verification_level),
                            "certificate": item.certificate,
                        }
                        for item in stress.weakened_candidates
                    ],
                }
                if stress is not None
                else None
            ),
            "admitted_lemma_key": (
                self.admitted_lemma.key if self.admitted_lemma is not None else None
            ),
            "metadata": self.metadata,
        }


class FrontierModifier(Protocol):
    def propose(
        self,
        lemma: PersonalLemma,
        direction: FrontierDirection,
        *,
        limit: int,
    ) -> list[FrontierCandidateProposal]: ...


class RuleBasedFrontierModifier:
    """Generate mathematically ordered neighbours for typed claims.

    The deterministic modifier intentionally has narrow coverage. It emits only transformations
    whose ordering relation can later be recomputed. Unsupported domains are delegated to an
    optional LLM modifier, but those candidates remain relation-unverified until a separate
    verifier proves the ordering.
    """

    def __init__(self, *, max_modulus: int = 10_000) -> None:
        self.max_modulus = max(2, max_modulus)
        self.parser = ClaimParser()

    def propose(
        self,
        lemma: PersonalLemma,
        direction: FrontierDirection,
        *,
        limit: int,
    ) -> list[FrontierCandidateProposal]:
        parsed = self.parser.parse(lemma.statement)
        proposals: list[FrontierCandidateProposal] = []
        if direction == FrontierDirection.STRENGTHEN_CONCLUSION:
            proposals.extend(self._strengthen_divisibility(parsed, limit=limit))
        elif direction == FrontierDirection.GENERALIZE_DOMAIN:
            proposals.extend(self._generalize_domain(parsed, limit=limit))
        return proposals[: max(0, limit)]

    def _strengthen_divisibility(
        self,
        parsed: ParsedClaim,
        *,
        limit: int,
    ) -> list[FrontierCandidateProposal]:
        if (
            parsed.kind != ClaimKind.DIVISIBILITY
            or parsed.expression is None
            or parsed.modulus is None
            or not parsed.variables
        ):
            return []
        modulus = abs(parsed.modulus)
        variable = parsed.variables[0]
        values: list[int] = []
        for factor in (2, 3, 5, 7, 11):
            candidate = modulus * factor
            if candidate <= self.max_modulus and candidate not in values:
                values.append(candidate)
        return [
            FrontierCandidateProposal(
                statement=(
                    f"{parsed.expression} is divisible by {candidate} "
                    f"for every integer {variable}"
                ),
                direction=FrontierDirection.STRENGTHEN_CONCLUSION,
                rationale=(
                    f"Test whether the certified modulus {modulus} can be strengthened to "
                    f"the multiple {candidate}."
                ),
                claimed_relation=f"{candidate} is a multiple of {modulus}",
            )
            for candidate in values[:limit]
        ]

    def _generalize_domain(
        self,
        parsed: ParsedClaim,
        *,
        limit: int,
    ) -> list[FrontierCandidateProposal]:
        # The current typed parser already expresses divisibility over all integers. There is no
        # sound deterministic wider domain available in this adapter. Returning no candidates is
        # more honest than inventing a merely different statement and calling it a generalization.
        del parsed, limit
        return []


class LLMFrontierModifier:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def propose(
        self,
        lemma: PersonalLemma,
        direction: FrontierDirection,
        *,
        limit: int,
    ) -> list[FrontierCandidateProposal]:
        prompt = (
            "Propose bounded modifications of a previously verified mathematical lemma. "
            "Each output must be a precise standalone statement, not a research slogan. "
            "Do not claim that any candidate is true. The requested transformation is "
            f"{direction.value}. Return at most {limit} candidates.\n\n"
            f"Verified parent lemma:\n{lemma.statement}\n\n"
            "For every candidate explain the claimed logical relation to the parent."
        )
        batch = run_sync(self.provider.complete_json(prompt, FrontierCandidateBatch))
        return [item for item in batch.candidates if item.direction == direction][:limit]


class CompositeFrontierModifier:
    def __init__(self, *modifiers: FrontierModifier) -> None:
        self.modifiers = modifiers

    def propose(
        self,
        lemma: PersonalLemma,
        direction: FrontierDirection,
        *,
        limit: int,
    ) -> list[FrontierCandidateProposal]:
        unique: dict[str, FrontierCandidateProposal] = {}
        for modifier in self.modifiers:
            try:
                items = modifier.propose(lemma, direction, limit=limit)
            except Exception:
                continue
            for item in items:
                key = " ".join(item.statement.casefold().split())
                unique.setdefault(key, item)
                if len(unique) >= limit:
                    return list(unique.values())
        return list(unique.values())


class FrontierRelationVerifier:
    """Recompute whether a candidate really moves in the claimed direction."""

    def __init__(self) -> None:
        self.parser = ClaimParser()

    def verify(
        self,
        parent_statement: str,
        candidate_statement: str,
        direction: FrontierDirection,
    ) -> tuple[FrontierRelation, str]:
        parent = self.parser.parse(parent_statement)
        candidate = self.parser.parse(candidate_statement)
        if candidate.kind == ClaimKind.UNKNOWN:
            return FrontierRelation.UNVERIFIED, "Candidate is outside the typed claim parser."
        if direction == FrontierDirection.STRENGTHEN_CONCLUSION:
            return self._divisibility_strengthening(parent, candidate)
        if direction == FrontierDirection.GENERALIZE_DOMAIN:
            if _same_typed_claim_except_domain(parent, candidate):
                if parent.domain == "naturals" and candidate.domain == "integers":
                    return (
                        FrontierRelation.CERTIFIED_GENERALIZATION,
                        "The predicate is unchanged and the domain widens from naturals to integers.",
                    )
            return FrontierRelation.UNVERIFIED, "No supported domain-widening relation was proved."
        return FrontierRelation.HEURISTIC_NEIGHBOR, (
            "The candidate is a research neighbour; no logical ordering certificate is available."
        )

    def _divisibility_strengthening(
        self,
        parent: ParsedClaim,
        candidate: ParsedClaim,
    ) -> tuple[FrontierRelation, str]:
        if (
            parent.kind != ClaimKind.DIVISIBILITY
            or candidate.kind != ClaimKind.DIVISIBILITY
            or parent.expression is None
            or candidate.expression is None
            or parent.modulus is None
            or candidate.modulus is None
        ):
            return FrontierRelation.UNVERIFIED, "Both claims must be typed divisibility statements."
        if not _alpha_equivalent_univariate(parent, candidate):
            return FrontierRelation.UNVERIFIED, "The polynomial bodies are not alpha-equivalent."
        parent_modulus = abs(parent.modulus)
        candidate_modulus = abs(candidate.modulus)
        if candidate_modulus <= parent_modulus or candidate_modulus % parent_modulus != 0:
            return FrontierRelation.UNVERIFIED, (
                "A strengthened divisibility conclusion must use a strict multiple of the parent modulus."
            )
        return (
            FrontierRelation.CERTIFIED_STRENGTHENING,
            f"Divisibility by {candidate_modulus} implies divisibility by {parent_modulus}.",
        )


class LemmaFrontierExplorer:
    """Push the boundary around admitted lemmas under dual proof/refutation pressure.

    A candidate that merely survives refutation is recorded as ``SURVIVED_NOT_PROVED``. It is
    admitted only after ``LemmaStressTester`` obtains an independent deterministic proof.
    """

    def __init__(
        self,
        *,
        library: PersonalMathlib,
        stress_tester: LemmaStressTester,
        modifier: FrontierModifier | None = None,
        relation_verifier: FrontierRelationVerifier | None = None,
    ) -> None:
        self.library = library
        self.stress_tester = stress_tester
        self.modifier = modifier or RuleBasedFrontierModifier()
        self.relation_verifier = relation_verifier or FrontierRelationVerifier()

    def push_boundary(
        self,
        lemma: PersonalLemma,
        direction: FrontierDirection,
        *,
        max_candidates: int = 10,
    ) -> list[FrontierAttempt]:
        proposals = self.modifier.propose(lemma, direction, limit=max_candidates)
        attempts: list[FrontierAttempt] = []
        for proposal in proposals[:max_candidates]:
            relation, relation_reason = self.relation_verifier.verify(
                lemma.statement,
                proposal.statement,
                direction,
            )
            candidate = FrontierCandidate(
                id=_candidate_id(lemma.key, proposal.statement, direction),
                parent_lemma_key=lemma.key,
                parent_statement=lemma.statement,
                statement=proposal.statement,
                direction=direction,
                rationale=proposal.rationale,
                relation=relation,
                relation_reason=relation_reason,
                source=("rule" if isinstance(self.modifier, RuleBasedFrontierModifier) else "composite"),
                metadata={"claimed_relation": proposal.claimed_relation},
            )
            attempt = self._evaluate(candidate)
            attempts.append(attempt)
            self.library.record_frontier_attempt(attempt.to_payload())
        return attempts

    def explore_library(
        self,
        *,
        directions: Iterable[FrontierDirection] = (
            FrontierDirection.STRENGTHEN_CONCLUSION,
            FrontierDirection.WEAKEN_PREMISE,
            FrontierDirection.GENERALIZE_DOMAIN,
        ),
        lemma_limit: int = 100,
        candidates_per_direction: int = 5,
    ) -> list[FrontierAttempt]:
        attempts: list[FrontierAttempt] = []
        for lemma in self.library.list_lemmas(limit=lemma_limit):
            for direction in directions:
                attempts.extend(
                    self.push_boundary(
                        lemma,
                        direction,
                        max_candidates=candidates_per_direction,
                    )
                )
        return attempts

    def _evaluate(self, candidate: FrontierCandidate) -> FrontierAttempt:
        try:
            report = self.stress_tester.stress(candidate.statement)
        except Exception as exc:
            return FrontierAttempt(
                candidate=candidate,
                status=FrontierStatus.ERROR,
                reason=f"Stress test failed: {type(exc).__name__}: {exc}",
            )

        if report.passed:
            admitted = self.library.add_symbolic_lemma(
                statement=candidate.statement,
                certificate=report.certificate,
                source_problem=candidate.parent_statement,
                source_run_id=candidate.id,
            )
            return FrontierAttempt(
                candidate=candidate,
                status=FrontierStatus.ADMITTED,
                reason=(
                    "The candidate survived adversarial refutation and obtained an independent "
                    "deterministic proof certificate."
                ),
                stress_report=report,
                admitted_lemma=admitted,
                metadata={
                    "frontier_relation_certified": candidate.relation
                    in {
                        FrontierRelation.CERTIFIED_STRENGTHENING,
                        FrontierRelation.CERTIFIED_GENERALIZATION,
                    }
                },
            )
        status_map = {
            StressStatus.REFUTED: FrontierStatus.REFUTED,
            StressStatus.WEAKENED: FrontierStatus.WEAKENED,
            StressStatus.KNOWN_REJECTED: FrontierStatus.KNOWN_REJECTED,
            StressStatus.UNSUPPORTED: FrontierStatus.UNSUPPORTED,
            StressStatus.INDEPENDENT_PROOF_FAILED: FrontierStatus.SURVIVED_NOT_PROVED,
        }
        return FrontierAttempt(
            candidate=candidate,
            status=status_map.get(report.status, FrontierStatus.SURVIVED_NOT_PROVED),
            reason=report.reason,
            stress_report=report,
        )


def _candidate_id(parent_key: str, statement: str, direction: FrontierDirection) -> str:
    payload = json.dumps(
        [parent_key, " ".join(statement.casefold().split()), direction.value],
        ensure_ascii=False,
    )
    return f"FR-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _same_typed_claim_except_domain(parent: ParsedClaim, candidate: ParsedClaim) -> bool:
    return (
        parent.kind == candidate.kind
        and parent.expression == candidate.expression
        and parent.lhs == candidate.lhs
        and parent.rhs == candidate.rhs
        and parent.modulus == candidate.modulus
        and parent.predicate == candidate.predicate
        and parent.premise == candidate.premise
        and parent.conclusion == candidate.conclusion
    )


def _alpha_equivalent_univariate(parent: ParsedClaim, candidate: ParsedClaim) -> bool:
    if not parent.variables or not candidate.variables:
        return False
    try:
        import sympy as sp

        source_symbol = sp.Symbol(parent.variables[0])
        target_symbol = sp.Symbol(candidate.variables[0])
        parent_expr = sp.sympify(parent.expression, locals={parent.variables[0]: source_symbol})
        candidate_expr = sp.sympify(candidate.expression, locals={candidate.variables[0]: target_symbol})
        renamed = candidate_expr.subs(target_symbol, source_symbol)
        return sp.expand(parent_expr - renamed) == 0
    except Exception:
        return False
