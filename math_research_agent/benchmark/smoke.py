from __future__ import annotations

import json
import math
import platform
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import ClaimVerdict, VerificationLevel


@dataclass(frozen=True, slots=True)
class SmokeCase:
    id: str
    problem: str
    expected_verdict: ClaimVerdict | None = None
    minimum_level: VerificationLevel = VerificationLevel.UNCHECKED


DEFAULT_SMOKE_CASES: tuple[SmokeCase, ...] = (
    SmokeCase(
        "divisibility-cubic-6",
        "Prove that n^3 - n is divisible by 6 for every integer n.",
        ClaimVerdict.SUPPORTED,
        VerificationLevel.SYMBOLIC,
    ),
    SmokeCase(
        "divisibility-fifth-30",
        "Prove that n^5 - n is divisible by 30 for every integer n.",
        ClaimVerdict.SUPPORTED,
        VerificationLevel.SYMBOLIC,
    ),
    SmokeCase(
        "false-euler-prime",
        "n^2 + n + 41 is prime for all n.",
        ClaimVerdict.REFUTED,
        VerificationLevel.SAMPLED_TESTS,
    ),
    SmokeCase(
        "false-odd-prime",
        "All odd numbers are prime.",
        ClaimVerdict.REFUTED,
        VerificationLevel.SAMPLED_TESTS,
    ),
    SmokeCase(
        "quadratic-equation",
        "Solve x^2 - 5*x + 6 = 0.",
        ClaimVerdict.SUPPORTED,
        VerificationLevel.SYMBOLIC,
    ),
    SmokeCase(
        "square-nonnegative",
        "Prove that x^2 >= 0.",
        ClaimVerdict.SUPPORTED,
        VerificationLevel.SYMBOLIC,
    ),
    SmokeCase(
        "difference-square",
        "Prove that (x - y)^2 >= 0.",
        ClaimVerdict.SUPPORTED,
        VerificationLevel.SYMBOLIC,
    ),
    SmokeCase(
        "even-product",
        "Prove that n^2 + n is divisible by 2 for every integer n.",
        ClaimVerdict.SUPPORTED,
        VerificationLevel.SYMBOLIC,
    ),
    SmokeCase(
        "false-divisibility-4",
        "n^2 + n is divisible by 4 for every integer n.",
        ClaimVerdict.REFUTED,
        VerificationLevel.SAMPLED_TESTS,
    ),
    SmokeCase(
        "complex-roots",
        "Solve x^2 + 1 = 0.",
        ClaimVerdict.SUPPORTED,
        VerificationLevel.SYMBOLIC,
    ),
)


class SmokeSuiteRunner:
    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        cases: tuple[SmokeCase, ...] = DEFAULT_SMOKE_CASES,
        profile_name: str = "deterministic-default",
    ) -> None:
        self.config = config or AgentConfig()
        self.cases = cases
        self.profile_name = profile_name

    def run(self, *, repeat: int = 1, sla_ms: float = 1000.0) -> dict[str, Any]:
        if repeat < 1:
            raise ValueError("repeat must be >= 1")
        rows: list[dict[str, Any]] = []
        all_elapsed: list[float] = []
        agent = MathResearchAgent(self.config)
        for case in self.cases:
            samples: list[float] = []
            report = None
            state = None
            for _ in range(repeat):
                started = time.perf_counter()
                report = agent.run(case.problem)
                samples.append((time.perf_counter() - started) * 1000)
                state = agent.last_state
            assert report is not None and state is not None
            elapsed_ms = median(samples)
            all_elapsed.extend(samples)
            verdict_ok = (
                case.expected_verdict is None
                or report.claim_verdict == case.expected_verdict
            )
            level_ok = report.verification_level >= case.minimum_level
            rows.append(
                {
                    "id": case.id,
                    "problem": case.problem,
                    "elapsed_ms_median": round(elapsed_ms, 3),
                    "elapsed_ms_max": round(max(samples), 3),
                    "llm_calls": report.run_metrics.llm_calls,
                    "tool_calls": report.run_metrics.tool_calls,
                    "event_count": report.run_metrics.event_count,
                    "compute_units": report.run_metrics.compute_units_spent,
                    "verdict": report.claim_verdict.value,
                    "verification_level": report.verification_level.name,
                    "confidence": report.confidence,
                    "stop_reason": (
                        report.run_metrics.stop_reason.value
                        if report.run_metrics.stop_reason
                        else None
                    ),
                    "stage_timings_ms": report.run_metrics.stage_timings_ms,
                    "verdict_ok": verdict_ok,
                    "level_ok": level_ok,
                    "sla_ok": elapsed_ms <= sla_ms,
                }
            )
        sorted_elapsed = sorted(all_elapsed)
        p95_index = max(0, math.ceil(0.95 * len(sorted_elapsed)) - 1)
        return {
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
            "profile": self.profile_name,
            "repeat": repeat,
            "sla_ms": sla_ms,
            "case_count": len(rows),
            "passed_expectations": sum(
                row["verdict_ok"] and row["level_ok"] for row in rows
            ),
            "passed_sla": sum(row["sla_ok"] for row in rows),
            "median_elapsed_ms": round(median(all_elapsed), 3),
            "p95_elapsed_ms": round(sorted_elapsed[p95_index], 3),
            "max_elapsed_ms": round(max(all_elapsed), 3),
            "total_llm_calls": sum(row["llm_calls"] for row in rows),
            "total_tool_calls": sum(row["tool_calls"] for row in rows),
            "total_compute_units": sum(row["compute_units"] for row in rows),
            "cases": rows,
        }


def full_local_config(work_dir: str | Path) -> AgentConfig:
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    return AgentConfig(
        swarm_enabled=True,
        swarm_agent_count=4,
        swarm_max_concurrent=4,
        strategy_memory_enabled=True,
        strategy_memory_path=str(root / "strategy.sqlite3"),
        negative_knowledge_enabled=True,
        negative_knowledge_path=str(root / "failures.sqlite3"),
        verification_cascade_enabled=True,
        audit_enabled=True,
        audit_log_path=str(root / "audit.jsonl"),
        audit_buffer_size=64,
    )


def render_smoke_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Math Research Agent Smoke Suite",
        "",
        f"- Profile: {result['profile']}",
        f"- Python: {result['environment']['python']}",
        f"- Platform: {result['environment']['platform']}",
        f"- Cases: {result['case_count']}",
        f"- Expectation passes: {result['passed_expectations']}/{result['case_count']}",
        f"- SLA passes: {result['passed_sla']}/{result['case_count']}",
        f"- Median elapsed: {result['median_elapsed_ms']:.3f} ms",
        f"- p95 elapsed: {result['p95_elapsed_ms']:.3f} ms",
        f"- Max elapsed: {result['max_elapsed_ms']:.3f} ms",
        f"- Total LLM calls: {result['total_llm_calls']}",
        f"- Total tool calls: {result['total_tool_calls']}",
        f"- Total compute units: {result['total_compute_units']}",
        "",
        "| Case | Verdict | Level | Median ms | Tools | Units | Expectations | SLA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["cases"]:
        expectation = "PASS" if row["verdict_ok"] and row["level_ok"] else "FAIL"
        sla = "PASS" if row["sla_ok"] else "FAIL"
        lines.append(
            f"| {row['id']} | {row['verdict']} | {row['verification_level']} | "
            f"{row['elapsed_ms_median']:.3f} | {row['tool_calls']} | "
            f"{row['compute_units']} | {expectation} | {sla} |"
        )
    return "\n".join(lines) + "\n"


def write_smoke_outputs(
    result: dict[str, Any],
    *,
    json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
) -> None:
    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if markdown_path is not None:
        path = Path(markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_smoke_markdown(result), encoding="utf-8")


def temporary_full_local_runner() -> tuple[SmokeSuiteRunner, tempfile.TemporaryDirectory[str]]:
    temp_dir = tempfile.TemporaryDirectory(prefix="mra-smoke-")
    return (
        SmokeSuiteRunner(
            full_local_config(temp_dir.name),
            profile_name="full-local-no-llm",
        ),
        temp_dir,
    )
