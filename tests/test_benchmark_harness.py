from __future__ import annotations

from math_research_agent.benchmark.runner import BenchmarkRunner, render_benchmark_markdown
from math_research_agent.benchmark.schemas import BenchmarkCase
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import ClaimVerdict, VerificationLevel


def test_benchmark_reports_pass_rate_per_level_without_overall_accuracy() -> None:
    cases = [
        BenchmarkCase(
            id="symbolic-1",
            source="miniF2F",
            problem_text="Prove that n^3 - n is divisible by 6 for every integer n.",
            expected_verdict=ClaimVerdict.SUPPORTED,
            expected_level=VerificationLevel.SYMBOLIC,
        ),
        BenchmarkCase(
            id="sampled-1",
            source="formal-conjectures",
            problem_text="Find counterexample to all odd numbers are prime.",
            expected_verdict=ClaimVerdict.REFUTED,
            expected_level=VerificationLevel.SAMPLED_TESTS,
        ),
    ]
    runner = BenchmarkRunner(lambda: MathResearchAgent(AgentConfig()))

    report = runner.run(cases)

    assert report.level_metrics["SYMBOLIC"].eligible_cases == 1
    assert report.level_metrics["SYMBOLIC"].pass_rate == 1.0
    assert report.level_metrics["SAMPLED_TESTS"].pass_rate == 1.0
    assert "overall_accuracy" not in report.model_dump()
    markdown = render_benchmark_markdown(report)
    assert "Pass rate by expected verification level" in markdown
    assert "| FORMAL |" in markdown


def test_benchmark_reports_compute_units_per_verification_bucket() -> None:
    runner = BenchmarkRunner(
        lambda: MathResearchAgent(
            AgentConfig(verification_cascade_enabled=True, compute_budget_units=50)
        )
    )
    report = runner.run(
        [
            BenchmarkCase(
                id="symbolic-cost",
                source="calibration",
                problem_text="Prove that n^3 - n is divisible by 6 for every integer n.",
                expected_verdict=ClaimVerdict.SUPPORTED,
                expected_level=VerificationLevel.SYMBOLIC,
            )
        ]
    )

    metrics = report.level_metrics["SYMBOLIC"]
    assert metrics.total_compute_units == 28
    assert metrics.mean_compute_units == 28.0
    assert report.cases[0].formal_attempted is False


def test_load_benchmark_jsonl_accepts_utf8_bom(tmp_path) -> None:
    from math_research_agent.benchmark.runner import load_benchmark_jsonl

    source = tmp_path / "bom-manifest.jsonl"
    source.write_text(
        '{"id":"bom-case","source":"local","problem_text":"Prove 1=1.","expected_level":0}\n',
        encoding="utf-8-sig",
    )

    cases = load_benchmark_jsonl(source)

    assert [case.id for case in cases] == ["bom-case"]
