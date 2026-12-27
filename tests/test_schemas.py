from __future__ import annotations

from math_research_agent.core.schemas import (
    ClaimVerdict,
    Hypothesis,
    HypothesisStatus,
    MathDomain,
    ProblemSpec,
    VerificationLevel,
)


def test_problem_spec_and_hypothesis_defaults() -> None:
    spec = ProblemSpec(
        original_text="Prove that n^3 - n is divisible by 6 for every integer n.",
        domain=MathDomain.NUMBER_THEORY,
        objects=["integer n"],
        assumptions=["n is an integer"],
        constraints=["for every integer n"],
        target_claim="n^3 - n is divisible by 6 for every integer n",
        recommended_tools=["symbolic", "brute_force", "counterexample_search"],
    )
    hypothesis = Hypothesis(
        id="H1",
        claim=spec.target_claim,
        domain=spec.domain,
        assumptions=spec.assumptions,
    )

    assert spec.domain == MathDomain.NUMBER_THEORY
    assert hypothesis.status == HypothesisStatus.PROPOSED
    assert hypothesis.score_history == []
    assert hypothesis.evidence_count == 0
    assert VerificationLevel.FORMAL == 5
    assert ClaimVerdict.UNRESOLVED.value == "unresolved"
