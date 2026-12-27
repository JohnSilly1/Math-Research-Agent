from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

from math_research_agent.audit.hash_chain import HashChainAuditLogger
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    MathDomain,
    StrategyMemoryRecord,
    VerificationLevel,
)
from math_research_agent.formal.checker import LeanCLIProofChecker
from math_research_agent.formal.provider import SubprocessFormalProver
from math_research_agent.formal.provider import StaticFormalProver
from math_research_agent.formal.tool import FormalProofTool
from math_research_agent.formal.translator import Lean4Translator
from math_research_agent.memory.sqlite_store import SQLiteStrategyMemory
from math_research_agent.research.claim_parser import ClaimParser
from math_research_agent.research.hypothesis_swarm import HypothesisSwarm
from math_research_agent.core.schemas import ProblemSpec


def _record(index: int) -> StrategyMemoryRecord:
    return StrategyMemoryRecord(
        id=f"SM-{index}",
        problem_text=f"Problem {index}: n^3-n divisible by 6",
        claim="n^3 - n is divisible by 6",
        domain=MathDomain.NUMBER_THEORY,
        strategy_name=f"strategy-{index}",
        strategy_description="Use residue classes.",
        tools=["symbolic_factorization"],
        verification_level=VerificationLevel.SYMBOLIC,
        claim_verdict=ClaimVerdict.SUPPORTED,
    )


class CountingBatchEmbedder:
    dimensions = 32
    model_id = "counting-batch-v1"

    def __init__(self) -> None:
        self.batch_calls = 0
        self.single_calls = 0

    def embed(self, text: str) -> list[float]:
        self.single_calls += 1
        vector = [0.0] * self.dimensions
        vector[len(text) % self.dimensions] = 1.0
        return vector

    def embed_many(self, texts):
        self.batch_calls += 1
        return [self.embed(text) for text in texts]


def test_batch_memory_uses_one_embedding_batch_and_one_transaction() -> None:
    embedder = CountingBatchEmbedder()
    store = SQLiteStrategyMemory(":memory:", embedder=embedder)

    ids = store.remember_many([_record(1), _record(2), _record(3)])

    assert ids == ["SM-1", "SM-2", "SM-3"]
    assert embedder.batch_calls == 1
    assert store.count() == 3


def test_buffered_audit_flushes_without_changing_chain(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    logger = HashChainAuditLogger(path, buffer_size=8)
    for index in range(3):
        logger.append("event", {"index": index})

    assert not path.exists()
    assert logger.pending_count == 3
    assert logger.verify().valid is True

    logger.flush()

    assert path.read_text(encoding="utf-8").count("\n") == 3
    reloaded = HashChainAuditLogger(path)
    assert reloaded.verify().valid is True


def test_run_metrics_expose_stage_latency_and_event_volume() -> None:
    agent = MathResearchAgent(AgentConfig())

    report = agent.run("Prove that n^3 - n is divisible by 6 for every integer n.")

    assert report.run_metrics.llm_calls == 0
    assert report.run_metrics.tool_calls == report.run_metrics.experiments_run
    assert report.run_metrics.event_count >= 1
    assert report.run_metrics.elapsed_ms < 1000.0
    assert report.run_metrics.stage_timings_ms["problem_analysis"] >= 0.0
    assert report.run_metrics.stage_timings_ms["verification_loop"] >= 0.0


class SlowRoleProvider:
    async def complete_text(self, prompt: str) -> str:
        return ""

    async def complete_json(self, prompt: str, schema):
        await asyncio.sleep(0.05)
        payload = json.loads(prompt)
        role = payload["input"]["generation_context"]["role"]
        return schema.model_validate(
            {
                "hypotheses": [
                    {
                        "claim": "n^3 - n is divisible by 6 for every integer n",
                        "proposed_proof_route": f"route-{role}",
                        "tests_to_run": ["bounded_integer_testing"],
                    }
                ]
            }
        )


def test_swarm_reports_real_bounded_concurrency() -> None:
    problem = ProblemSpec(
        original_text="Prove that n^3 - n is divisible by 6 for every integer n.",
        domain=MathDomain.NUMBER_THEORY,
        target_claim="n^3 - n is divisible by 6 for every integer n",
        requested_output="proof",
        recommended_tools=["brute_force"],
    )
    swarm = HypothesisSwarm(
        SlowRoleProvider(),
        llm_enabled=True,
        agent_count=4,
        max_concurrent=4,
        timeout_seconds=2.0,
    )

    _, summary = swarm.generate(problem)

    assert summary.completed_agents == 4
    assert summary.max_concurrent_observed >= 2
    assert summary.wall_time_ms < sum(run.duration_ms for run in summary.agent_runs)


def test_lean_probe_reports_missing_executable_without_throwing() -> None:
    probe = LeanCLIProofChecker(("definitely-not-a-real-lean-command",)).probe()

    assert probe.available is False
    assert probe.return_code is None
    assert "not found" in probe.error.lower()


def test_missing_lean_runtime_is_structured_tool_error_not_rejection() -> None:
    checker = LeanCLIProofChecker(("definitely-not-a-real-lean-command",))
    claim = ClaimParser().parse("x^2 >= 0")

    result = FormalProofTool(StaticFormalProver("by positivity"), checker).run(
        claim,
        hypothesis_id="H1",
        timeout_seconds=1.0,
    )

    assert result.status.value == "error"
    assert result.verification_level == VerificationLevel.UNCHECKED
    assert "unavailable" in (result.error or "").lower()


def test_subprocess_formal_prover_uses_json_stdin_stdout() -> None:
    script = (
        "import json,sys; request=json.load(sys.stdin); "
        "assert request['task']=='synthesize_lean4_proof_term'; "
        "json.dump({'proof_term':'by omega'}, sys.stdout)"
    )
    prover = SubprocessFormalProver((sys.executable, "-c", script))
    claim = ClaimParser().parse("n^3 - n is divisible by 6 for every integer n")
    translation = Lean4Translator().translate(claim, theorem_name="test_theorem")

    candidate = prover.propose_proof(claim, translation, timeout_seconds=2.0)

    assert candidate.proof_term == "by omega"
    assert candidate.provider_name == "subprocess-formal-prover"
