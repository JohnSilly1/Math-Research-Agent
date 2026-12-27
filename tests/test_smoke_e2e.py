from __future__ import annotations

from math_research_agent.benchmark.smoke import SmokeSuiteRunner
from math_research_agent.core.config import AgentConfig


def test_ten_case_deterministic_smoke_suite_stays_under_one_second_each() -> None:
    result = SmokeSuiteRunner(AgentConfig()).run(repeat=1, sla_ms=1000.0)

    assert result["case_count"] == 10
    assert result["passed_expectations"] == 10
    assert result["passed_sla"] == 10
    assert result["total_llm_calls"] == 0
