from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import sympy as sp
from pydantic import Field

from math_research_agent.core.schemas import StrictBaseModel, VerificationLevel
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.sync import run_sync
from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.knowledge import canonical_lemma_key
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.protocols import ProofSearchEnvironment
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


class LemmaProposal(StrictBaseModel):
    statement: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    verification_hint: str = "deterministic"


class LemmaProposalBatch(StrictBaseModel):
    lemmas: list[LemmaProposal] = Field(default_factory=list, max_length=8)


@dataclass(frozen=True, slots=True)
class LemmaCandidate:
    key: str
    statement: str
    rationale: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LemmaVerification:
    candidate: LemmaCandidate
    admitted: bool
    level: VerificationLevel
    reason: str
    search_result: SearchResult | None = None
    certificate: dict[str, Any] = field(default_factory=dict)
    stress_report: dict[str, Any] = field(default_factory=dict)


class LemmaEnvironmentResolver(Protocol):
    def __call__(self, statement: str) -> ProofSearchEnvironment | None: ...


class HeuristicLemmaProposer:
    """Conservative, domain-aware bridge-lemma proposer."""

    def propose(self, current_state: str, goal_state: str) -> list[LemmaCandidate]:
        parsed = ClaimParser().parse(goal_state)
        if parsed.kind != ClaimKind.DIVISIBILITY or parsed.modulus is None or parsed.expression is None:
            return []
        variable = parsed.variables[0]
        factors = sp.factorint(abs(parsed.modulus))
        candidates: list[LemmaCandidate] = []
        for prime, exponent in sorted(factors.items()):
            prime_power = int(prime**exponent)
            if prime_power == abs(parsed.modulus):
                continue
            statement = (
                f"{parsed.expression} is divisible by {prime_power} "
                f"for every integer {variable}"
            )
            candidates.append(
                LemmaCandidate(
                    key=canonical_lemma_key(statement),
                    statement=statement,
                    rationale=(
                        f"Divisibility by the prime-power factor {prime_power} is an "
                        "independently checkable bridge to the target modulus."
                    ),
                    source="heuristic_prime_power_decomposition",
                    metadata={
                        "prime": int(prime),
                        "exponent": int(exponent),
                        "modulus": prime_power,
                    },
                )
            )
        expression = sp.sympify(parsed.expression, locals={variable: sp.Symbol(variable)})
        factorization = sp.sstr(sp.factor(expression))
        if factorization != sp.sstr(expression):
            statement = f"{parsed.expression} = {factorization}"
            candidates.append(
                LemmaCandidate(
                    key=canonical_lemma_key(statement),
                    statement=statement,
                    rationale="A factorization identity may expose the arithmetic structure.",
                    source="heuristic_factorization",
                    metadata={"edge_type": "lemma_invention", "kind": "identity"},
                )
            )
        return candidates


class AbductiveLemmaGenerator:
    """Generate bridge lemmas, then admit only independently verified candidates."""

    def __init__(
        self,
        *,
        resolver: LemmaEnvironmentResolver,
        limits: SearchLimits | None = None,
        llm_provider: LLMProvider | None = None,
        llm_enabled: bool = False,
        max_candidates: int = 6,
        stress_tester: Any | None = None,
    ) -> None:
        self.resolver = resolver
        self.limits = limits or SearchLimits(max_iterations=64, timeout_seconds=5.0)
        self.llm_provider = llm_provider
        self.llm_enabled = llm_enabled and llm_provider is not None
        self.max_candidates = max(1, max_candidates)
        self.stress_tester = stress_tester
        self.heuristic = HeuristicLemmaProposer()
        self.last_llm_error: str | None = None

    def propose(self, current_state: str, goal_state: str) -> list[LemmaCandidate]:
        candidates = self.heuristic.propose(current_state, goal_state)
        if self.llm_enabled and self.llm_provider is not None:
            prompt = (
                "Propose independently verifiable intermediate mathematical lemmas. "
                "Do not claim that any lemma is true. Return only bridge statements that "
                "can be checked by symbolic or formal tools.\n\n"
                f"Current state:\n{current_state}\n\nGoal:\n{goal_state}\n"
            )
            try:
                batch = run_sync(self.llm_provider.complete_json(prompt, LemmaProposalBatch))
                for proposal in batch.lemmas:
                    candidates.append(
                        LemmaCandidate(
                            key=canonical_lemma_key(proposal.statement),
                            statement=proposal.statement,
                            rationale=proposal.rationale,
                            source="llm_abduction_unverified",
                            metadata={"verification_hint": proposal.verification_hint},
                        )
                    )
            except Exception as exc:
                self.last_llm_error = f"{type(exc).__name__}: {exc}"

        unique: dict[str, LemmaCandidate] = {}
        for candidate in candidates:
            unique.setdefault(candidate.key, candidate)
        return list(unique.values())[: self.max_candidates]

    def verify(self, candidates: list[LemmaCandidate]) -> list[LemmaVerification]:
        results: list[LemmaVerification] = []
        for candidate in candidates:
            if self.stress_tester is not None:
                report = self.stress_tester.stress(candidate.statement)
                search = report.independent_result
                results.append(
                    LemmaVerification(
                        candidate=candidate,
                        admitted=bool(report.passed),
                        level=(
                            VerificationLevel.SYMBOLIC
                            if report.passed
                            else VerificationLevel.UNCHECKED
                        ),
                        reason=report.reason,
                        search_result=search,
                        certificate=dict(report.certificate),
                        stress_report={
                            "status": report.status.value,
                            "counterexample": report.counterexample,
                            "consistency_ok": report.consistency_ok,
                            "weakened_count": len(report.weakened_candidates),
                        },
                    )
                )
                for weakened in report.weakened_candidates:
                    weakened_candidate = LemmaCandidate(
                        key=canonical_lemma_key(weakened.statement),
                        statement=weakened.statement,
                        rationale=weakened.reason,
                        source="adversarial_weakening",
                        metadata={
                            "weakened_from": candidate.key,
                            "edge_type": "lemma_invention",
                        },
                    )
                    results.append(
                        LemmaVerification(
                            candidate=weakened_candidate,
                            admitted=True,
                            level=weakened.verification_level,
                            reason=weakened.reason,
                            search_result=weakened.search_result,
                            certificate=dict(weakened.certificate),
                            stress_report={
                                "status": "weakened_and_independently_verified",
                                "original_candidate": candidate.key,
                            },
                        )
                    )
                continue

            environment = self.resolver(candidate.statement)
            if environment is None:
                results.append(
                    LemmaVerification(
                        candidate=candidate,
                        admitted=False,
                        level=VerificationLevel.UNCHECKED,
                        reason="No deterministic proof environment supports this lemma.",
                    )
                )
                continue
            search = ProofMCTS(environment, self.limits).search()
            admitted = search.outcome == SearchOutcome.PROVED
            certificate = search.best_path[-1].certificate if search.best_path else {}
            results.append(
                LemmaVerification(
                    candidate=candidate,
                    admitted=admitted,
                    level=(VerificationLevel.SYMBOLIC if admitted else VerificationLevel.UNCHECKED),
                    reason=(
                        "The lemma was independently verified by a deterministic proof environment."
                        if admitted
                        else f"Lemma verification ended with {search.outcome.value}."
                    ),
                    search_result=search,
                    certificate=dict(certificate),
                )
            )
        return results

    def propose_and_verify(self, current_state: str, goal_state: str) -> list[LemmaVerification]:
        return self.verify(self.propose(current_state, goal_state))


def lemma_id(statement: str) -> str:
    return f"L-{hashlib.sha256(statement.encode('utf-8')).hexdigest()[:12]}"
