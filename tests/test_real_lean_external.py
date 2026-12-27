from __future__ import annotations

import os
import shlex
from pathlib import Path

import pytest

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import ClaimVerdict, VerificationLevel
from math_research_agent.formal.checker import LeanCLIProofChecker
from math_research_agent.formal.provider import StaticFormalProver


def _checker_or_skip() -> LeanCLIProofChecker:
    if os.getenv("MRA_RUN_EXTERNAL_LEAN_TESTS") != "1":
        pytest.skip("Set MRA_RUN_EXTERNAL_LEAN_TESTS=1 to run real Lean/Mathlib tests.")
    command = tuple(shlex.split(os.getenv("MRA_LEAN_COMMAND", "lake env lean")))
    project = os.getenv("MRA_LEAN_PROJECT_DIR")
    checker = LeanCLIProofChecker(command, project_dir=Path(project) if project else None)
    probe = checker.probe()
    if not probe.available:
        pytest.skip(f"Real Lean/Mathlib environment unavailable: {probe.error}")
    return checker


def test_real_lean_cli_accepts_kernel_checked_source() -> None:
    checker = _checker_or_skip()

    result = checker.check("import Mathlib\n\nexample : True := by trivial\n", timeout_seconds=30)

    assert result.accepted is True
    assert result.return_code == 0


def test_real_agent_can_reach_formal_with_real_lean() -> None:
    checker = _checker_or_skip()
    agent = MathResearchAgent(
        AgentConfig(formal_enabled=True),
        formal_prover=StaticFormalProver("by positivity"),
        lean_checker=checker,
    )

    report = agent.run("Prove that x^2 >= 0.")

    assert report.claim_verdict == ClaimVerdict.PROVEN
    assert report.verification_level == VerificationLevel.FORMAL
