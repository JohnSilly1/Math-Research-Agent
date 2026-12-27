from __future__ import annotations

import time

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    VerificationLevel,
)
from math_research_agent.math_tools.safe_execution import run_tool_safely


def test_run_tool_safely_converts_timeout_to_error_result() -> None:
    def slow_tool() -> ExperimentResult:
        time.sleep(0.05)
        return ExperimentResult(
            id="E-H1-slow",
            hypothesis_id="H1",
            tool_name="slow_tool",
            status=ExperimentStatus.PASSED,
        )

    result, duration_ms = run_tool_safely(
        "slow_tool",
        "H1",
        "test claim",
        0.001,
        slow_tool,
    )

    assert result.status == ExperimentStatus.ERROR
    assert result.verification_level == VerificationLevel.UNCHECKED
    assert "timed out" in (result.error or "")
    assert result.input_data["claim"] == "test claim"
    assert result.input_data["tool_name"] == "slow_tool"
    assert duration_ms >= 0


def test_run_tool_safely_converts_tool_exception_to_error_result() -> None:
    def broken_tool() -> ExperimentResult:
        raise ValueError("bad tool input")

    result, _ = run_tool_safely(
        "broken_tool",
        "H1",
        "test claim",
        1.0,
        broken_tool,
    )

    assert result.status == ExperimentStatus.ERROR
    assert result.error == "bad tool input"
