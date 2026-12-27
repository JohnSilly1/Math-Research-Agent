from __future__ import annotations

from math_research_agent.core.schemas import (
    ClaimVerdict,
    CriticIssue,
    CriticReport,
    CriticSeverity,
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    HypothesisStatus,
    MathDomain,
    ProblemSpec,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.math_tools.verifier import Verifier
from math_research_agent.reports.markdown_report import MarkdownReportWriter
from math_research_agent.research.claim_parser import ClaimParser
from math_research_agent.research.epistemic_arena import EpistemicArena


def test_counterexample_refutes_immediately() -> None:
    parsed = ClaimParser().parse("all odd numbers are prime")
    hypothesis = Hypothesis(
        id="H1",
        claim="all odd numbers are prime",
        domain=MathDomain.NUMBER_THEORY,
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
        experiments=[
            ExperimentResult(
                id="E1",
                hypothesis_id="H1",
                tool_name="counterexample_search",
                status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
                verification_level=VerificationLevel.SAMPLED_TESTS,
                counterexample={"n": 9},
                output_data={"counterexample_validated": True},
                score_delta=-1.0,
            )
        ],
    )

    EpistemicArena().update_statuses([hypothesis])

    assert hypothesis.status == HypothesisStatus.REFUTED


def test_invalid_counterexample_candidate_does_not_refute() -> None:
    parsed = ClaimParser().parse("all primes are odd")
    hypothesis = Hypothesis(
        id="H1",
        claim="all primes are odd",
        domain=MathDomain.NUMBER_THEORY,
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
        experiments=[
            ExperimentResult(
                id="E1",
                hypothesis_id="H1",
                tool_name="counterexample_search",
                status=ExperimentStatus.FAILED,
                verification_level=VerificationLevel.UNCHECKED,
                counterexample={"n": 9},
                output_data={"counterexample_validated": False},
                score_delta=-0.50,
            )
        ],
    )

    EpistemicArena().update_statuses([hypothesis])

    assert hypothesis.status != HypothesisStatus.REFUTED


def test_invalid_counterexample_candidate_does_not_poison_final_report() -> None:
    parsed = ClaimParser().parse("all primes are odd")
    state = TaskState(original_problem="Find counterexample to all primes are odd.")
    state.problem_spec = ProblemSpec(
        original_text=state.original_problem,
        domain=MathDomain.NUMBER_THEORY,
        objects=["prime integers"],
        assumptions=["claim is universally quantified over integers"],
        constraints=["for every prime integer"],
        target_claim="all primes are odd",
        requested_output="counterexample",
        recommended_tools=["counterexample_search"],
    )
    hypothesis = Hypothesis(
        id="H1",
        claim="all primes are odd",
        domain=MathDomain.NUMBER_THEORY,
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
    )
    state.add_hypothesis(hypothesis)
    state.add_experiment_result(
        ExperimentResult(
            id="E1",
            hypothesis_id="H1",
            tool_name="counterexample_search",
            status=ExperimentStatus.FAILED,
            verification_level=VerificationLevel.UNCHECKED,
            counterexample={"n": 9},
            output_data={"counterexample_validated": False},
            score_delta=-0.50,
        )
    )
    for existing in state.hypotheses:
        state.add_verifier_result(Verifier().verify(existing))
    EpistemicArena().update_statuses(state.hypotheses)

    report = MarkdownReportWriter().build(state)

    assert state.hypotheses[0].counterexamples == []
    assert report.claim_verdict != ClaimVerdict.REFUTED
    assert "Invalid candidate rejected" in report.markdown


def test_weaker_hypothesis_can_be_deprecated_after_enough_evidence() -> None:
    stronger = Hypothesis(
        id="H1",
        claim="stronger supported claim",
        domain=MathDomain.NUMBER_THEORY,
        score_history=[0.80, 0.85, 0.90],
        evidence_count=3,
        status=HypothesisStatus.SUPPORTED,
    )
    weaker = Hypothesis(
        id="H2",
        claim="weaker supported claim",
        domain=MathDomain.NUMBER_THEORY,
        score_history=[0.05, 0.10, 0.05],
        evidence_count=3,
        status=HypothesisStatus.SUPPORTED,
    )

    arena = EpistemicArena(base_margin=0.10, min_evidence_for_deprecation=3)
    arena.update_statuses([stronger, weaker])

    assert stronger.status == HypothesisStatus.SUPPORTED
    assert weaker.status == HypothesisStatus.DEPRECATED


def test_unsupported_hypothesis_cannot_deprecate_supported_hypothesis() -> None:
    stronger_score_but_unsupported = Hypothesis(
        id="H1",
        claim="unsupported high score",
        domain=MathDomain.NUMBER_THEORY,
        score_history=[0.95, 0.95, 0.95],
        evidence_count=3,
        status=HypothesisStatus.TESTING,
        experiments=[
            ExperimentResult(
                id="E1",
                hypothesis_id="H1",
                tool_name="counterexample_search",
                status=ExperimentStatus.UNSUPPORTED,
            )
        ],
    )
    supported = Hypothesis(
        id="H2",
        claim="supported lower score",
        domain=MathDomain.NUMBER_THEORY,
        score_history=[0.40, 0.40, 0.40],
        evidence_count=3,
        status=HypothesisStatus.SUPPORTED,
    )

    arena = EpistemicArena(base_margin=0.10, min_evidence_for_deprecation=3)
    arena.update_statuses([stronger_score_but_unsupported, supported])

    assert supported.status == HypothesisStatus.SUPPORTED


def test_blocking_critic_issue_prevents_deprecation() -> None:
    stronger = Hypothesis(
        id="H1",
        claim="stronger supported claim",
        domain=MathDomain.NUMBER_THEORY,
        score_history=[0.90, 0.90, 0.90],
        evidence_count=3,
        status=HypothesisStatus.SUPPORTED,
    )
    weaker = Hypothesis(
        id="H2",
        claim="weaker claim",
        domain=MathDomain.NUMBER_THEORY,
        score_history=[0.10, 0.10, 0.10],
        evidence_count=3,
        status=HypothesisStatus.SUPPORTED,
    )
    critic_report = CriticReport(
        id="C1",
        issues=[
            CriticIssue(
                id="CI-H1",
                severity=CriticSeverity.ERROR,
                message="blocking issue",
                hypothesis_id="H1",
                blocking=True,
            )
        ],
    )

    arena = EpistemicArena(base_margin=0.10, min_evidence_for_deprecation=3)
    arena.update_statuses([stronger, weaker], [critic_report])

    assert weaker.status == HypothesisStatus.SUPPORTED
