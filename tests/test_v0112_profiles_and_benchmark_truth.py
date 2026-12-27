from __future__ import annotations

from pathlib import Path

from math_research_agent.benchmark.runner import BenchmarkRunner, render_benchmark_markdown
from math_research_agent.benchmark.schemas import BenchmarkCase
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.profiles import (
    ArchitectureProfile,
    active_architecture_components,
    apply_architecture_profile,
    profile_integrity,
)
from math_research_agent.core.schemas import ClaimVerdict, VerificationLevel
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib


def test_research_profile_activates_coherent_architecture(tmp_path: Path) -> None:
    config = apply_architecture_profile(
        AgentConfig(),
        ArchitectureProfile.RESEARCH,
        state_dir=tmp_path / "state",
    )

    assert config.iterative_refinement_enabled is True
    assert config.strategy_memory_enabled is True
    assert config.negative_knowledge_enabled is True
    assert config.proof_search_enabled is True
    assert config.proof_search_mode == "hierarchical-dual"
    assert config.proof_search_lemma_invention_enabled is True
    assert config.personal_mathlib_enabled is True
    assert config.verification_cascade_enabled is True
    assert config.audit_enabled is True
    assert config.swarm_enabled is False
    ok, missing = profile_integrity(config)
    assert ok is True
    assert missing == []
    assert "strategy_memory" in active_architecture_components(config)


def test_maximal_profile_adds_swarm_without_disabling_research_components(
    tmp_path: Path,
) -> None:
    config = apply_architecture_profile(
        AgentConfig(),
        ArchitectureProfile.MAXIMAL,
        state_dir=tmp_path / "state",
    )

    assert config.swarm_enabled is True
    assert config.verification_cascade_enabled is True
    assert config.strategy_memory_enabled is True
    assert profile_integrity(config) == (True, [])


def test_personal_mathlib_creates_missing_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "state" / "personal.sqlite"

    library = PersonalMathlib(path)
    library.close()

    assert path.exists()


def test_telemetry_only_case_is_not_counted_as_a_pass() -> None:
    runner = BenchmarkRunner(lambda: MathResearchAgent(AgentConfig()))
    report = runner.run(
        [
            BenchmarkCase(
                id="telemetry",
                source="IMO",
                problem_text="Find all functions f satisfying f(x)=f(x).",
                expected_level=VerificationLevel.UNCHECKED,
                metadata={"evaluation_mode": "telemetry_only"},
            )
        ]
    )

    case = report.cases[0]
    assert report.scored_case_count == 0
    assert report.telemetry_case_count == 1
    assert case.scored is False
    assert case.passed is None
    assert case.success_at_k is None
    assert report.level_metrics["UNCHECKED"].eligible_cases == 0
    assert report.level_metrics["UNCHECKED"].pass_rate is None


def test_benchmark_captures_agent_answer_and_diagnostics() -> None:
    runner = BenchmarkRunner(lambda: MathResearchAgent(AgentConfig()))
    report = runner.run(
        [
            BenchmarkCase(
                id="symbolic",
                source="control",
                problem_text="Prove that n^3 - n is divisible by 6 for every integer n.",
                expected_level=VerificationLevel.SYMBOLIC,
                expected_verdict=ClaimVerdict.SUPPORTED,
            )
        ]
    )

    attempt = report.cases[0].attempts[0]
    assert attempt.agent_report is not None
    assert attempt.agent_markdown
    assert attempt.final_answer
    assert attempt.proof_search_outcome is not None
    markdown = render_benchmark_markdown(report)
    assert "## Case results" in markdown
    assert "Agent final answer" in markdown
    assert "Prove that n^3 - n" in markdown
