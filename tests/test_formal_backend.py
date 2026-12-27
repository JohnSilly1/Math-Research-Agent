from __future__ import annotations

import hashlib

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    ExperimentResult,
    ExperimentStatus,
    FormalProofCandidate,
    Hypothesis,
    LeanCheckResult,
    MathDomain,
    VerificationLevel,
)
from math_research_agent.formal.tool import FormalProofTool
from math_research_agent.math_tools.verifier import Verifier
from math_research_agent.research.claim_parser import ClaimParser


class StubProver:
    name = "stub-prover"

    def __init__(self, proof_term: str = "by omega", *, raises: bool = False) -> None:
        self.proof_term = proof_term
        self.raises = raises

    def propose_proof(self, claim, translation, *, timeout_seconds):
        if self.raises:
            raise RuntimeError("prover unavailable")
        return FormalProofCandidate(
            proof_term=self.proof_term,
            provider_name=self.name,
            model_name="stub-model",
        )


class StubChecker:
    name = "stub-lean-checker"

    def __init__(self, accepted: bool) -> None:
        self.accepted = accepted
        self.sources: list[str] = []

    def check(self, source: str, *, timeout_seconds: float) -> LeanCheckResult:
        self.sources.append(source)
        return LeanCheckResult(
            accepted=self.accepted,
            return_code=0 if self.accepted else 1,
            stderr="" if self.accepted else "type mismatch",
            checker_name=self.name,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            command=["lean", "Main.lean"],
        )


def _hypothesis_with_result(result: ExperimentResult) -> Hypothesis:
    parsed = ClaimParser().parse(
        "n^3 - n is divisible by 6 for every integer n"
    )
    return Hypothesis(
        id="H1",
        claim=parsed.normalized_claim,
        domain=MathDomain.NUMBER_THEORY,
        experiments=[result],
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
    )


def test_formal_result_requires_lean_acceptance() -> None:
    parsed = ClaimParser().parse(
        "n^3 - n is divisible by 6 for every integer n"
    )
    checker = StubChecker(accepted=True)
    result = FormalProofTool(StubProver(), checker).run(
        parsed,
        hypothesis_id="H1",
        timeout_seconds=1.0,
    )

    assert result.status == ExperimentStatus.FORMAL_ACCEPTED
    assert result.verification_level == VerificationLevel.FORMAL
    assert result.formal_attempt is not None
    assert result.formal_attempt.accepted_by_lean is True
    assert "theorem mra_" in checker.sources[0]
    assert "(n : ℤ)" in checker.sources[0]
    verified = Verifier().verify(_hypothesis_with_result(result))
    assert verified.level == VerificationLevel.FORMAL
    assert verified.proof_available is True


def test_rejected_lean_candidate_stays_unchecked() -> None:
    parsed = ClaimParser().parse(
        "n^3 - n is divisible by 6 for every integer n"
    )
    result = FormalProofTool(StubProver(), StubChecker(accepted=False)).run(
        parsed,
        hypothesis_id="H1",
        timeout_seconds=1.0,
    )

    assert result.status == ExperimentStatus.FORMAL_REJECTED
    assert result.verification_level == VerificationLevel.UNCHECKED
    assert Verifier().verify(_hypothesis_with_result(result)).level == VerificationLevel.UNCHECKED


def test_forged_formal_level_without_checker_artifact_is_ignored() -> None:
    forged = ExperimentResult(
        id="E-forged",
        hypothesis_id="H1",
        tool_name="untrusted",
        status=ExperimentStatus.FORMAL_ACCEPTED,
        verification_level=VerificationLevel.FORMAL,
    )

    verified = Verifier().verify(_hypothesis_with_result(forged))

    assert verified.level == VerificationLevel.UNCHECKED
    assert verified.proof_available is False



def test_tampered_formal_source_digest_is_ignored() -> None:
    parsed = ClaimParser().parse(
        "n^3 - n is divisible by 6 for every integer n"
    )
    result = FormalProofTool(StubProver(), StubChecker(accepted=True)).run(
        parsed,
        hypothesis_id="H1",
        timeout_seconds=1.0,
    )
    assert result.formal_attempt is not None
    result.formal_attempt.assembled_lean_source += "\n-- tampered"

    verified = Verifier().verify(_hypothesis_with_result(result))

    assert verified.level == VerificationLevel.UNCHECKED


def test_full_agent_promotes_to_formal_only_through_checker() -> None:
    agent = MathResearchAgent(
        AgentConfig(formal_enabled=True),
        formal_prover=StubProver(),
        lean_checker=StubChecker(accepted=True),
    )

    report = agent.run("Prove that n^3 - n is divisible by 6 for every integer n.")

    assert report.claim_verdict == ClaimVerdict.PROVEN
    assert report.verification_level == VerificationLevel.FORMAL
    assert any(
        result.status == ExperimentStatus.FORMAL_ACCEPTED
        for result in report.experiments
    )


def test_formal_provider_exception_becomes_structured_error() -> None:
    agent = MathResearchAgent(
        AgentConfig(formal_enabled=True),
        formal_prover=StubProver(raises=True),
        lean_checker=StubChecker(accepted=True),
    )

    report = agent.run("Prove that n^3 - n is divisible by 6 for every integer n.")
    formal_result = next(
        result for result in report.experiments if result.tool_name == "lean4_formal_prover"
    )

    assert formal_result.status == ExperimentStatus.ERROR
    assert formal_result.verification_level == VerificationLevel.UNCHECKED
    assert formal_result.error == "prover unavailable"
    assert report.verification_level == VerificationLevel.SYMBOLIC


def test_symbolic_flag_can_never_masquerade_as_formal_proof() -> None:
    result = ExperimentResult(
        id="E-symbolic",
        hypothesis_id="H1",
        tool_name="sympy_factor",
        status=ExperimentStatus.SYMBOLIC_SUPPORT,
        verification_level=VerificationLevel.SYMBOLIC,
    )
    hypothesis = _hypothesis_with_result(result)

    verified = Verifier(symbolic_proof_sufficient=True).verify(hypothesis)

    assert verified.level == VerificationLevel.SYMBOLIC
    assert verified.proof_available is False
    assert verified.details["formal_promotion_forbidden"] is True
