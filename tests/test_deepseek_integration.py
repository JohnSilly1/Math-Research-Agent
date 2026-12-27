from __future__ import annotations

import hashlib
from collections import defaultdict, deque

from math_research_agent.benchmark.raw_formal import RawFormalAttemptRunner
from math_research_agent.benchmark.runner import BenchmarkRunner
from math_research_agent.benchmark.schemas import BenchmarkCase
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    LeanCheckResult,
    VerificationLevel,
)
from math_research_agent.formal.provider import LLMFormalProver
from math_research_agent.formal.translator import Lean4Translator
from math_research_agent.llm.telemetry import LLMUsageSnapshot
from math_research_agent.research.claim_parser import ClaimParser


class TelemetryQueueProvider:
    model = "test-deepseek-model"

    def __init__(self, responses: dict[str, list[dict]]) -> None:
        self.responses = defaultdict(deque)
        for name, values in responses.items():
            self.responses[name].extend(values)
        self._usage = LLMUsageSnapshot()

    async def complete_text(self, prompt: str) -> str:
        self._increment()
        return ""

    async def complete_json(self, prompt: str, schema):
        self._increment()
        return schema.model_validate(self.responses[schema.__name__].popleft())

    def usage_snapshot(self) -> LLMUsageSnapshot:
        return self._usage

    def _increment(self) -> None:
        self._usage = LLMUsageSnapshot(
            api_requests=self._usage.api_requests + 1,
            prompt_tokens=self._usage.prompt_tokens + 100,
            completion_tokens=self._usage.completion_tokens + 40,
            reasoning_tokens=self._usage.reasoning_tokens + 20,
            cached_prompt_tokens=self._usage.cached_prompt_tokens + 10,
            total_tokens=self._usage.total_tokens + 140,
        )


class AcceptingChecker:
    name = "fake-lean"

    def check(self, source: str, *, timeout_seconds: float) -> LeanCheckResult:
        return LeanCheckResult(
            accepted=True,
            return_code=0,
            checker_name=self.name,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        )


class RejectingChecker:
    name = "fake-lean"

    def check(self, source: str, *, timeout_seconds: float) -> LeanCheckResult:
        return LeanCheckResult(
            accepted=False,
            return_code=1,
            stderr="proof rejected",
            checker_name=self.name,
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        )


def _agent_responses() -> dict[str, list[dict]]:
    return {
        "ProblemAnalysisProposal": [
            {
                "domain": "number_theory",
                "objects": ["integer n"],
                "assumptions": ["n is an integer"],
                "constraints": ["for every integer n"],
                "target_claim": "n^3 - n is divisible by 6 for every integer n",
                "requested_output": "proof",
                "recommended_tools": ["brute_force", "symbolic"],
                "ambiguities": [],
            }
        ],
        "StrategyProposalBatch": [
            {
                "strategies": [
                    {
                        "name": "factor",
                        "description": "factor exactly",
                        "tools": ["symbolic_factorization"],
                    }
                ]
            }
        ],
        "HypothesisProposalBatch": [
            {
                "hypotheses": [
                    {
                        "claim": "n^3 - n is divisible by 6 for every integer n",
                        "proposed_proof_route": "factor consecutive integers",
                        "tests_to_run": ["symbolic_factorization"],
                    },
                    {
                        "claim": "n^3 - n is divisible by 3 for every integer n",
                        "proposed_proof_route": "residue classes mod 3",
                        "tests_to_run": ["bounded_integer_testing"],
                    },
                    {
                        "claim": "n^3 - n is divisible by 2 for every integer n",
                        "proposed_proof_route": "parity",
                        "tests_to_run": ["bounded_integer_testing"],
                    },
                ]
            }
        ],
    }


def test_agent_reports_provider_token_usage_delta() -> None:
    provider = TelemetryQueueProvider(_agent_responses())
    agent = MathResearchAgent(
        AgentConfig(llm_enabled=True),
        llm_provider=provider,
    )

    report = agent.run("Prove that n^3 - n is divisible by 6 for every integer n.")

    assert report.run_metrics.llm_calls == 3
    assert report.run_metrics.llm_api_requests == 3
    assert report.run_metrics.llm_prompt_tokens == 300
    assert report.run_metrics.llm_completion_tokens == 120
    assert report.run_metrics.llm_reasoning_tokens == 60
    assert report.run_metrics.llm_cached_prompt_tokens == 30
    assert report.run_metrics.llm_total_tokens == 420
    assert report.run_metrics.llm_model == "test-deepseek-model"
    assert report.run_metrics.llm_provider_name == "TelemetryQueueProvider"


def test_llm_formal_prover_only_returns_untrusted_candidate() -> None:
    provider = TelemetryQueueProvider(
        {"LeanProofProposal": [{"proof_term": "by omega"}]}
    )
    claim = ClaimParser().parse(
        "n^3 - n is divisible by 6 for every integer n"
    )
    translation = Lean4Translator().translate(claim, theorem_name="candidate_test")

    candidate = LLMFormalProver(provider).propose_proof(
        claim,
        translation,
        timeout_seconds=10.0,
    )

    assert candidate.proof_term == "by omega"
    assert candidate.metadata["candidate_only"] is True
    assert candidate.metadata["lean_gatekeeper_required"] is True


def test_raw_formal_baseline_uses_exact_manifest_statement_and_real_checker_gate() -> None:
    provider = TelemetryQueueProvider(
        {"LeanProofProposal": [{"proof_term": "by omega"}]}
    )
    runner = RawFormalAttemptRunner(provider, AcceptingChecker())
    case = BenchmarkCase(
        id="mini-test",
        source="miniF2F",
        problem_text="Prove that n^3 - n is divisible by 6 for every integer n.",
        expected_level=VerificationLevel.FORMAL,
        expected_verdict=ClaimVerdict.PROVEN,
        theorem_name="mini_test",
        lean_statement="theorem mini_test (n : ℤ) : (6 : ℤ) ∣ n^3 - n",
    )

    result = runner(case, 1)

    assert result.passed is True
    assert result.observed_level == VerificationLevel.FORMAL
    assert result.observed_verdict == ClaimVerdict.PROVEN
    assert result.formal_attempted is True
    assert result.llm_api_requests == 1
    assert result.llm_total_tokens == 140


def test_benchmark_multiple_attempts_reports_success_at_k_without_aggregate_accuracy() -> None:
    runner = BenchmarkRunner(
        lambda: MathResearchAgent(AgentConfig()),
        attempts_per_case=3,
    )
    report = runner.run(
        [
            BenchmarkCase(
                id="repeat",
                source="local",
                problem_text="Prove that n^3 - n is divisible by 6 for every integer n.",
                expected_level=VerificationLevel.SYMBOLIC,
                expected_verdict=ClaimVerdict.SUPPORTED,
            )
        ]
    )

    case = report.cases[0]
    assert case.attempts_requested == 3
    assert case.attempts_completed == 3
    assert case.passed_attempts == 3
    assert case.success_at_k is True
    assert report.level_metrics["SYMBOLIC"].total_attempts == 3
    assert report.level_metrics["SYMBOLIC"].attempt_pass_rate == 1.0
    assert "overall_accuracy" not in report.model_dump()


def test_raw_formal_rejection_never_assigns_formal() -> None:
    provider = TelemetryQueueProvider(
        {"LeanProofProposal": [{"proof_term": "by omega"}]}
    )
    runner = RawFormalAttemptRunner(provider, RejectingChecker())
    case = BenchmarkCase(
        id="rejected",
        source="local",
        problem_text="Prove that n^3 - n is divisible by 6 for every integer n.",
        expected_level=VerificationLevel.FORMAL,
        expected_verdict=ClaimVerdict.PROVEN,
        lean_statement="theorem rejected (n : ℤ) : (6 : ℤ) ∣ n^3 - n",
    )

    result = runner(case, 1)

    assert result.passed is False
    assert result.observed_level == VerificationLevel.UNCHECKED
    assert result.observed_verdict == ClaimVerdict.UNRESOLVED
    assert result.error is None


def test_raw_formal_manifest_cannot_inject_second_declaration() -> None:
    provider = TelemetryQueueProvider(
        {"LeanProofProposal": [{"proof_term": "by trivial"}]}
    )
    runner = RawFormalAttemptRunner(provider, AcceptingChecker())
    case = BenchmarkCase(
        id="unsafe",
        source="local",
        problem_text="Prove True.",
        expected_level=VerificationLevel.FORMAL,
        lean_statement="theorem safe : True\naxiom injected : False",
    )

    result = runner(case, 1)

    assert result.passed is False
    assert result.formal_attempted is False
    assert result.llm_api_requests == 0
    assert "forbidden top-level declaration" in (result.error or "")
