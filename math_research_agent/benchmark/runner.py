from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from math_research_agent.benchmark.schemas import (
    BenchmarkAttemptResult,
    BenchmarkCase,
    BenchmarkCaseResult,
    BenchmarkReport,
    VerificationLevelMetrics,
)
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.schemas import ClaimVerdict, VerificationLevel


class BenchmarkRunner:
    def __init__(
        self,
        agent_factory: Callable[[], MathResearchAgent],
        *,
        benchmark_name: str = "math-research-agent-benchmark",
        attempts_per_case: int = 1,
        run_configuration: dict[str, Any] | None = None,
        attempt_runner: Callable[[BenchmarkCase, int], BenchmarkAttemptResult] | None = None,
        mode: str = "agent",
        capture_agent_reports: bool = True,
    ) -> None:
        if attempts_per_case < 1:
            raise ValueError("attempts_per_case must be >= 1")
        self.agent_factory = agent_factory
        self.attempt_runner = attempt_runner
        self.mode = mode
        self.benchmark_name = benchmark_name
        self.attempts_per_case = attempts_per_case
        self.run_configuration = dict(run_configuration or {})
        self.capture_agent_reports = capture_agent_reports

    def run(self, cases: Iterable[BenchmarkCase]) -> BenchmarkReport:
        case_list = list(cases)
        results = [self._run_case(case) for case in case_list]
        level_metrics = {
            level.name: self._metrics_for_level(level, results)
            for level in VerificationLevel
        }
        source_counts = Counter(case.source for case in case_list)
        observed_counts = Counter(result.observed_level.name for result in results)
        scored_count = sum(case.is_scored for case in case_list)
        telemetry_count = len(case_list) - scored_count
        return BenchmarkReport(
            benchmark_name=self.benchmark_name,
            case_count=len(case_list),
            scored_case_count=scored_count,
            telemetry_case_count=telemetry_count,
            attempts_per_case=self.attempts_per_case,
            mode=self.mode,
            source_counts=dict(sorted(source_counts.items())),
            observed_level_counts={
                level.name: observed_counts.get(level.name, 0)
                for level in VerificationLevel
            },
            level_metrics=level_metrics,
            cases=results,
            run_configuration=self.run_configuration,
            notes=[
                "Only cases with evaluation_mode='scored' contribute to pass rates.",
                "Telemetry-only cases report observed verification, answers, diagnostics, and "
                "costs but are never counted as passed merely because UNCHECKED >= UNCHECKED.",
                "A scored case passes its level bucket when at least one separate run meets "
                "observed_level >= expected_level and the optional verdict requirement.",
                "success_at_k is the observed any-success indicator for executed scored attempts; "
                "it is not an unbiased pass@k estimator.",
                "Compute units and LLM tokens are operational telemetry, not mathematical evidence.",
            ],
        )

    def _run_case(self, case: BenchmarkCase) -> BenchmarkCaseResult:
        attempts = [
            self._run_attempt(case, attempt_index=index)
            for index in range(1, self.attempts_per_case + 1)
        ]
        best = max(attempts, key=_attempt_rank)
        passed_attempts = sum(attempt.passed is True for attempt in attempts)
        successful_transport = [attempt for attempt in attempts if attempt.error is None]
        error = None
        if not successful_transport:
            error = "; ".join(
                f"attempt {attempt.attempt_index}: {attempt.error}"
                for attempt in attempts
                if attempt.error
            ) or "All attempts failed before producing a report."
        scored = case.is_scored
        return BenchmarkCaseResult(
            case_id=case.id,
            source=case.source,
            problem_text=case.problem_text,
            semantic_conventions=case.semantic_conventions,
            tags=list(case.tags),
            metadata=dict(case.metadata),
            evaluation_mode=case.resolved_evaluation_mode,
            scored=scored,
            expected_level=case.expected_level,
            expected_verdict=case.expected_verdict,
            observed_level=best.observed_level,
            observed_verdict=best.observed_verdict,
            level_requirement_met=best.level_requirement_met if scored else None,
            verdict_requirement_met=best.verdict_requirement_met if scored else None,
            passed=(passed_attempts > 0) if scored else None,
            elapsed_ms=round(sum(attempt.elapsed_ms for attempt in attempts), 3),
            compute_units_spent=sum(
                attempt.compute_units_spent for attempt in attempts
            ),
            formal_attempted=any(attempt.formal_attempted for attempt in attempts),
            attempts_requested=self.attempts_per_case,
            attempts_completed=len(successful_transport),
            passed_attempts=passed_attempts,
            success_at_k=(passed_attempts > 0) if scored else None,
            llm_calls=sum(attempt.llm_calls for attempt in attempts),
            llm_api_requests=sum(attempt.llm_api_requests for attempt in attempts),
            llm_prompt_tokens=sum(attempt.llm_prompt_tokens for attempt in attempts),
            llm_completion_tokens=sum(
                attempt.llm_completion_tokens for attempt in attempts
            ),
            llm_reasoning_tokens=sum(
                attempt.llm_reasoning_tokens for attempt in attempts
            ),
            llm_cached_prompt_tokens=sum(
                attempt.llm_cached_prompt_tokens for attempt in attempts
            ),
            llm_total_tokens=sum(attempt.llm_total_tokens for attempt in attempts),
            attempts=attempts,
            error=error,
        )

    def _run_attempt(
        self,
        case: BenchmarkCase,
        *,
        attempt_index: int,
    ) -> BenchmarkAttemptResult:
        if self.attempt_runner is not None:
            result = self.attempt_runner(case, attempt_index)
            if not case.is_scored:
                return result.model_copy(
                    update={
                        "scored": False,
                        "level_requirement_met": None,
                        "verdict_requirement_met": None,
                        "passed": None,
                    }
                )
            return result
        started = time.perf_counter()
        report_payload: dict[str, Any] | None = None
        report_markdown: str | None = None
        proof_search_supported: bool | None = None
        proof_search_outcome: str | None = None
        stop_reason: str | None = None
        final_answer: str | None = None
        known_gaps: list[str] = []
        try:
            report = self.agent_factory().run(
                case.problem_text,
                semantic_conventions=case.semantic_conventions,
                run_metadata={
                    "benchmark_case_id": case.id,
                    "benchmark_source": case.source,
                    "benchmark_split": case.split,
                    # Benchmark execution is evaluation by default.  Learning eligibility must
                    # be an explicit opt-in rather than an accidental consequence of missing
                    # metadata.
                    "training_eligible": case.metadata.get("training_eligible", False),
                    "development_regression": case.metadata.get(
                        "development_regression", False
                    ),
                    "evaluation_mode": case.resolved_evaluation_mode,
                },
            )
            observed_level = report.verification_level
            observed_verdict = report.claim_verdict
            metrics = report.run_metrics
            compute_units_spent = metrics.compute_units_spent
            formal_attempted = any(
                experiment.input_data.get("request_name") == "formal_proof"
                or experiment.tool_name == "lean4_formal_prover"
                for experiment in report.experiments
            )
            proof_search_supported = report.proof_search_summary.supported
            proof_search_outcome = report.proof_search_summary.outcome.value
            stop_reason = metrics.stop_reason.value if metrics.stop_reason is not None else None
            final_answer = report.final_answer
            known_gaps = list(report.known_gaps)
            if self.capture_agent_reports:
                report_payload = report.model_dump(mode="json")
                report_markdown = report.markdown
            error = None
        except Exception as exc:
            observed_level = VerificationLevel.UNCHECKED
            observed_verdict = ClaimVerdict.UNRESOLVED
            compute_units_spent = 0
            formal_attempted = False
            metrics = None
            error = str(exc)
        scored = case.is_scored
        level_met = observed_level >= case.expected_level if scored else None
        verdict_met = (
            case.expected_verdict is None or observed_verdict == case.expected_verdict
        ) if scored else None
        passed = (
            error is None and bool(level_met) and bool(verdict_met)
        ) if scored else None
        return BenchmarkAttemptResult(
            attempt_index=attempt_index,
            scored=scored,
            observed_level=observed_level,
            observed_verdict=observed_verdict,
            level_requirement_met=level_met,
            verdict_requirement_met=verdict_met,
            passed=passed,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            compute_units_spent=compute_units_spent,
            formal_attempted=formal_attempted,
            llm_calls=metrics.llm_calls if metrics is not None else 0,
            llm_api_requests=metrics.llm_api_requests if metrics is not None else 0,
            llm_prompt_tokens=metrics.llm_prompt_tokens if metrics is not None else 0,
            llm_completion_tokens=(
                metrics.llm_completion_tokens if metrics is not None else 0
            ),
            llm_reasoning_tokens=(
                metrics.llm_reasoning_tokens if metrics is not None else 0
            ),
            llm_cached_prompt_tokens=(
                metrics.llm_cached_prompt_tokens if metrics is not None else 0
            ),
            llm_total_tokens=metrics.llm_total_tokens if metrics is not None else 0,
            proof_search_supported=proof_search_supported,
            proof_search_outcome=proof_search_outcome,
            stop_reason=stop_reason,
            final_answer=final_answer,
            known_gaps=known_gaps,
            agent_report=report_payload,
            agent_markdown=report_markdown,
            error=error,
        )

    @staticmethod
    def _metrics_for_level(
        level: VerificationLevel,
        results: list[BenchmarkCaseResult],
    ) -> VerificationLevelMetrics:
        eligible = [
            result
            for result in results
            if result.scored and result.expected_level == level
        ]
        attempted = [result for result in eligible if result.attempts_completed > 0]
        passed = [result for result in attempted if result.passed is True]
        attempts = [attempt for result in eligible for attempt in result.attempts]
        completed_attempts = [attempt for attempt in attempts if attempt.error is None]
        passed_attempts = [attempt for attempt in completed_attempts if attempt.passed is True]
        total_compute = sum(result.compute_units_spent for result in eligible)
        return VerificationLevelMetrics(
            level=level,
            eligible_cases=len(eligible),
            attempted_cases=len(attempted),
            passed_cases=len(passed),
            pass_rate=(len(passed) / len(eligible)) if eligible else None,
            total_attempts=len(completed_attempts),
            passed_attempts=len(passed_attempts),
            attempt_pass_rate=(
                len(passed_attempts) / len(completed_attempts)
                if completed_attempts
                else None
            ),
            total_compute_units=total_compute,
            mean_compute_units=(total_compute / len(completed_attempts))
            if completed_attempts
            else None,
            total_llm_api_requests=sum(
                result.llm_api_requests for result in eligible
            ),
            total_llm_tokens=sum(result.llm_total_tokens for result in eligible),
            total_reasoning_tokens=sum(
                result.llm_reasoning_tokens for result in eligible
            ),
        )


def _attempt_rank(
    attempt: BenchmarkAttemptResult,
) -> tuple[int, int, int, int, int, float]:
    return (
        int(attempt.passed is True),
        int(attempt.error is None),
        int(attempt.level_requirement_met is True),
        int(attempt.verdict_requirement_met is True),
        int(attempt.observed_level),
        -attempt.elapsed_ms,
    )


def load_benchmark_jsonl(path: str | Path) -> list[BenchmarkCase]:
    source_path = Path(path)
    cases: list[BenchmarkCase] = []
    for line_number, line in enumerate(source_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            cases.append(BenchmarkCase.model_validate_json(line))
        except Exception as exc:
            raise ValueError(f"Invalid benchmark case at line {line_number}.") from exc
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark case ids must be unique.")
    return cases


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    lines = [
        f"# {report.benchmark_name}",
        "",
        f"Cases: {report.case_count}",
        f"Scored cases: {report.scored_case_count}",
        f"Telemetry-only cases: {report.telemetry_case_count}",
        f"Attempts per case: {report.attempts_per_case}",
        f"Mode: {report.mode}",
        "",
        "## Pass rate by expected verification level",
        "",
        "| Level | Eligible | Attempted | Passed | Success@k | Attempts | Attempt pass | Units | LLM requests | LLM tokens | Reasoning tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in VerificationLevel:
        metrics = report.level_metrics[level.name]
        rate = "n/a" if metrics.pass_rate is None else f"{metrics.pass_rate:.3f}"
        attempt_rate = (
            "n/a"
            if metrics.attempt_pass_rate is None
            else f"{metrics.attempt_pass_rate:.3f}"
        )
        lines.append(
            f"| {level.name} | {metrics.eligible_cases} | {metrics.attempted_cases} | "
            f"{metrics.passed_cases} | {rate} | {metrics.total_attempts} | "
            f"{attempt_rate} | {metrics.total_compute_units} | "
            f"{metrics.total_llm_api_requests} | {metrics.total_llm_tokens} | "
            f"{metrics.total_reasoning_tokens} |"
        )
    lines.extend(["", "## Observed verification levels", ""])
    for level in VerificationLevel:
        lines.append(f"- {level.name}: {report.observed_level_counts.get(level.name, 0)}")

    lines.extend(["", "## Case results", ""])
    for case in report.cases:
        lines.extend(
            [
                f"### {case.case_id}",
                "",
                f"- Evaluation: {case.evaluation_mode}",
                f"- Semantic conventions: "
                f"{json.dumps(case.semantic_conventions.model_dump(mode='json'), sort_keys=True)}",
                f"- Observed: {case.observed_level.name} / {case.observed_verdict.value}",
                f"- Scored pass: {'n/a' if case.passed is None else str(case.passed).lower()}",
                f"- Elapsed ms: {case.elapsed_ms:.3f}",
                f"- LLM requests/tokens/reasoning: {case.llm_api_requests} / "
                f"{case.llm_total_tokens} / {case.llm_reasoning_tokens}",
                "",
                "**Problem**",
                "",
                case.problem_text,
                "",
            ]
        )
        best = max(case.attempts, key=_attempt_rank) if case.attempts else None
        if best is not None:
            lines.extend(
                [
                    f"- Proof search: supported={best.proof_search_supported}; "
                    f"outcome={best.proof_search_outcome}",
                    f"- Stop reason: {best.stop_reason}",
                ]
            )
            if best.final_answer:
                lines.extend(["", "**Agent final answer**", "", best.final_answer, ""])
            if best.known_gaps:
                lines.extend(["**Known gaps**", ""])
                lines.extend(f"- {gap}" for gap in best.known_gaps)
                lines.append("")
            if best.error:
                lines.extend([f"- Error: {best.error}", ""])

    if report.run_configuration:
        lines.extend(["", "## Run configuration", ""])
        for key, value in sorted(report.run_configuration.items()):
            lines.append(f"- {key}: {value}")
    lines.extend(["", *[f"- {note}" for note in report.notes], ""])
    return "\n".join(lines)


def write_benchmark_report(
    report: BenchmarkReport,
    *,
    json_path: str | Path,
    markdown_path: str | Path | None = None,
    case_report_dir: str | Path | None = None,
) -> None:
    json_target = Path(json_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if markdown_path is not None:
        markdown_target = Path(markdown_path)
        markdown_target.parent.mkdir(parents=True, exist_ok=True)
        markdown_target.write_text(render_benchmark_markdown(report), encoding="utf-8")
    if case_report_dir is not None:
        root = Path(case_report_dir)
        root.mkdir(parents=True, exist_ok=True)
        for case in report.cases:
            for attempt in case.attempts:
                if attempt.agent_markdown:
                    target = root / f"{case.case_id}__attempt-{attempt.attempt_index}.md"
                    target.write_text(attempt.agent_markdown, encoding="utf-8")
