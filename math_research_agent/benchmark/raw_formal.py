from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Sequence

from math_research_agent.benchmark.schemas import BenchmarkAttemptResult, BenchmarkCase
from math_research_agent.core.schemas import (
    ClaimVerdict,
    LeanTranslation,
    VerificationLevel,
)
from math_research_agent.formal.checker import LeanProofChecker
from math_research_agent.formal.provider import LLMFormalProver
from math_research_agent.formal.tool import assemble_lean_source, validate_formal_candidate
from math_research_agent.formal.translator import Lean4Translator
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.telemetry import LLMUsageSnapshot
from math_research_agent.research.claim_parser import ClaimParser
from math_research_agent.research.problem_analyzer import ProblemAnalyzer


class RawFormalAttemptRunner:
    """One direct LLM proof-term attempt followed by the same real Lean gatekeeper.

    This deliberately bypasses strategy selection, swarm, memory, critic, and the verification
    cascade. It is intended as a comparable raw-model baseline, not as an agent result.
    """

    def __init__(
        self,
        provider: LLMProvider,
        checker: LeanProofChecker,
        *,
        timeout_seconds: float = 120.0,
        formal_cost_units: int = 100,
        translator: Lean4Translator | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if formal_cost_units < 1:
            raise ValueError("formal_cost_units must be >= 1")
        self.provider = provider
        self.checker = checker
        self.timeout_seconds = timeout_seconds
        self.formal_cost_units = formal_cost_units
        self.problem_analyzer = ProblemAnalyzer(llm_enabled=False)
        self.claim_parser = ClaimParser()
        self.translator = translator or Lean4Translator()
        self.prover = LLMFormalProver(provider, name="raw-llm-formal-baseline")

    def __call__(self, case: BenchmarkCase, attempt_index: int) -> BenchmarkAttemptResult:
        started = time.perf_counter()
        usage_before = _usage_snapshot(self.provider)
        formal_attempted = False
        compute_units = 0
        try:
            problem = self.problem_analyzer.analyze(case.problem_text)
            parsed_claim = self.claim_parser.parse(problem.target_claim)
            translation = self._translation_for(case, parsed_claim)
            formal_attempted = True
            compute_units = self.formal_cost_units
            candidate = self.prover.propose_proof(
                parsed_claim,
                translation,
                timeout_seconds=self.timeout_seconds,
            )
            validate_formal_candidate(candidate)
            source = assemble_lean_source(
                translation.imports,
                translation.theorem_statement,
                candidate,
            )
            check = self.checker.check(source, timeout_seconds=self.timeout_seconds)
            if check.return_code is None:
                raise RuntimeError(
                    check.stderr or "Lean checker did not produce an exit code."
                )
            accepted = bool(check.accepted and check.return_code == 0)
            observed_level = (
                VerificationLevel.FORMAL if accepted else VerificationLevel.UNCHECKED
            )
            observed_verdict = (
                ClaimVerdict.PROVEN if accepted else ClaimVerdict.UNRESOLVED
            )
            error = None
        except Exception as exc:
            observed_level = VerificationLevel.UNCHECKED
            observed_verdict = ClaimVerdict.UNRESOLVED
            error = str(exc)

        usage = _usage_snapshot(self.provider).delta(usage_before)
        level_met = observed_level >= case.expected_level
        verdict_met = (
            case.expected_verdict is None
            or observed_verdict == case.expected_verdict
        )
        return BenchmarkAttemptResult(
            attempt_index=attempt_index,
            observed_level=observed_level,
            observed_verdict=observed_verdict,
            level_requirement_met=level_met,
            verdict_requirement_met=verdict_met,
            passed=error is None and level_met and verdict_met,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            compute_units_spent=compute_units,
            formal_attempted=formal_attempted,
            llm_calls=1 if formal_attempted else 0,
            llm_api_requests=usage.api_requests,
            llm_prompt_tokens=usage.prompt_tokens,
            llm_completion_tokens=usage.completion_tokens,
            llm_reasoning_tokens=usage.reasoning_tokens,
            llm_cached_prompt_tokens=usage.cached_prompt_tokens,
            llm_total_tokens=usage.total_tokens,
            error=error,
        )

    def _translation_for(self, case: BenchmarkCase, parsed_claim) -> LeanTranslation:
        if case.lean_statement is None:
            theorem_name = case.theorem_name or _benchmark_theorem_name(case.id)
            return self.translator.translate(parsed_claim, theorem_name=theorem_name)

        statement = _validated_statement(case.lean_statement)
        imports = _validated_imports(case.lean_imports)
        theorem_name = case.theorem_name or _theorem_name_from_statement(statement)
        return LeanTranslation(
            theorem_name=theorem_name,
            theorem_statement=statement,
            imports=imports,
            translator="benchmark-manifest-exact-v1",
            source_claim=case.problem_text,
        )


def _usage_snapshot(provider: LLMProvider) -> LLMUsageSnapshot:
    snapshot = getattr(provider, "usage_snapshot", None)
    if not callable(snapshot):
        return LLMUsageSnapshot()
    value = snapshot()
    return value if isinstance(value, LLMUsageSnapshot) else LLMUsageSnapshot()


def _benchmark_theorem_name(case_id: str) -> str:
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:12]
    return f"benchmark_{digest}"


def _theorem_name_from_statement(statement: str) -> str:
    match = re.match(r"theorem\s+([A-Za-z][A-Za-z0-9_]*)\b", statement)
    if match is None:
        raise ValueError("Could not extract a safe theorem name from lean_statement")
    return match.group(1)


def _validated_imports(imports: Sequence[str]) -> list[str]:
    validated: list[str] = []
    for module in imports:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*", module):
            raise ValueError(f"Unsafe Lean import module: {module!r}")
        validated.append(module)
    return validated or ["Mathlib"]


def _validated_statement(statement: str) -> str:
    normalized = statement.strip()
    if not normalized.startswith("theorem "):
        raise ValueError("lean_statement must start with 'theorem '")
    if ":=" in normalized:
        raise ValueError("lean_statement must not include ':=' or a proof body")
    if len(normalized) > 100_000:
        raise ValueError("lean_statement is too large")
    lowered = "\n" + normalized.lower()
    forbidden = (
        "\nimport ",
        "\naxiom ",
        "\nunsafe ",
        "\ndef ",
        "\nopaque ",
        "\nexample ",
        "\nset_option ",
        "\nnamespace ",
        "\nsection ",
        "\nend ",
    )
    if any(token in lowered for token in forbidden):
        raise ValueError("lean_statement contains a forbidden top-level declaration")
    if lowered.count("\ntheorem ") != 1:
        raise ValueError("lean_statement must contain exactly one theorem declaration")
    return normalized
