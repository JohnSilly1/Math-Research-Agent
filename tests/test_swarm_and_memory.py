from __future__ import annotations

import json

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    HypothesisStatus,
    MathDomain,
    ProblemSpec,
    StrategyMemoryRecord,
    VerificationLevel,
    VerifierResult,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.memory.embedding import (
    MathNormalizedHashEmbedder,
    cosine_similarity,
)
from math_research_agent.memory.schemas import StrategyMemoryQuery
from math_research_agent.memory.service import StrategyMemoryService
from math_research_agent.memory.sqlite_store import SQLiteStrategyMemory
from math_research_agent.research.claim_parser import ClaimParser
from math_research_agent.research.epistemic_arena import EpistemicArena
from math_research_agent.research.hypothesis_swarm import HypothesisSwarm


def _problem() -> ProblemSpec:
    return ProblemSpec(
        original_text="Prove that n^3 - n is divisible by 6 for every integer n.",
        domain=MathDomain.NUMBER_THEORY,
        assumptions=["n is an integer"],
        target_claim="n^3 - n is divisible by 6 for every integer n",
        requested_output="proof",
        recommended_tools=["brute_force", "counterexample_search", "symbolic"],
    )


def _record(
    *,
    record_id: str,
    domain: MathDomain,
    tools: list[str],
    tags: list[str],
    metadata: dict[str, object] | None = None,
) -> StrategyMemoryRecord:
    return StrategyMemoryRecord(
        id=record_id,
        problem_text="Prove a divisibility statement.",
        claim="n^3 - n is divisible by 6",
        domain=domain,
        strategy_name="Residue classes modulo 6",
        strategy_description="Split into exhaustive residue classes.",
        tools=tools,
        verification_level=VerificationLevel.SYMBOLIC,
        claim_verdict=ClaimVerdict.SUPPORTED,
        tags=tags,
        metadata=metadata or {},
    )


def test_math_normalization_keeps_alpha_equivalent_claims_close() -> None:
    embedder = MathNormalizedHashEmbedder(dimensions=256)

    left = embedder.embed("n^3 - n is divisible by 6 for every integer n")
    renamed = embedder.embed("k^3 - k is divisible by 6 for every integer k")
    unrelated = embedder.embed("solve x^2 + 5*x + 6 = 0 over the real numbers")

    assert embedder.canonicalize("n^3 - n") == embedder.canonicalize("k^3 - k")
    assert cosine_similarity(left, renamed) > 0.99
    assert cosine_similarity(left, renamed) > cosine_similarity(left, unrelated)


def test_sqlite_memory_combines_structured_filters_and_vector_ranking() -> None:
    store = SQLiteStrategyMemory(":memory:", embedder=MathNormalizedHashEmbedder(128))
    store.remember(
        _record(
            record_id="SM-nt",
            domain=MathDomain.NUMBER_THEORY,
            tools=["modular_arithmetic", "symbolic_factorization"],
            tags=["proven-route", "divisibility"],
            metadata={"source": "benchmark", "accepted": True},
        )
    )
    store.remember(
        _record(
            record_id="SM-algebra",
            domain=MathDomain.ALGEBRA,
            tools=["algebra_solve"],
            tags=["equation"],
        )
    )

    matches = store.search(
        StrategyMemoryQuery(
            text="k^3-k is divisible by 6 for every integer k",
            domain=MathDomain.NUMBER_THEORY,
            required_tools=["modular_arithmetic"],
            required_tags=["divisibility"],
            metadata_equals={"source": "benchmark", "accepted": True},
            min_verification_level=VerificationLevel.SYMBOLIC,
            top_k=5,
        )
    )

    assert store.count() == 2
    assert [match.record.id for match in matches] == ["SM-nt"]
    assert matches[0].similarity > 0.3


def test_memory_does_not_persist_sampled_support_as_success() -> None:
    store = SQLiteStrategyMemory(":memory:")
    service = StrategyMemoryService(
        store,
        min_write_level=VerificationLevel.SYMBOLIC,
    )
    state = TaskState(original_problem=_problem().original_text, problem_spec=_problem())
    parsed = ClaimParser().parse(_problem().target_claim)
    hypothesis = Hypothesis(
        id="H1",
        claim=_problem().target_claim,
        domain=MathDomain.NUMBER_THEORY,
        proposed_proof_route="Test a bounded range.",
        tests_to_run=["bounded_integer_testing"],
        status=HypothesisStatus.SUPPORTED,
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
        verifier_results=[
            VerifierResult(
                id="V-H1",
                hypothesis_id="H1",
                level=VerificationLevel.SAMPLED_TESTS,
                supports_claim=True,
                proof_available=False,
                reason="Only bounded samples passed.",
            )
        ],
    )
    state.hypotheses.append(hypothesis)

    written = service.remember_successes(state)

    assert written == []
    assert store.count() == 0


def test_validated_counterexample_route_can_be_remembered() -> None:
    store = SQLiteStrategyMemory(":memory:")
    service = StrategyMemoryService(store)
    problem = ProblemSpec(
        original_text="Find a counterexample to all odd numbers are prime.",
        domain=MathDomain.NUMBER_THEORY,
        target_claim="all odd numbers are prime",
        requested_output="counterexample",
        recommended_tools=["counterexample_search"],
    )
    parsed = ClaimParser().parse(problem.target_claim)
    hypothesis = Hypothesis(
        id="H1",
        claim=problem.target_claim,
        domain=problem.domain,
        proposed_proof_route="Search odd integers and validate any candidate.",
        tests_to_run=["counterexample_search"],
        status=HypothesisStatus.REFUTED,
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
        experiments=[
            ExperimentResult(
                id="E1",
                hypothesis_id="H1",
                tool_name="counterexample_search",
                status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
                verification_level=VerificationLevel.SAMPLED_TESTS,
                counterexample={"n": 9},
                output_data={"counterexample_validated": True},
                score_delta=-1.0,
            )
        ],
        verifier_results=[
            VerifierResult(
                id="V-H1",
                hypothesis_id="H1",
                level=VerificationLevel.SAMPLED_TESTS,
                supports_claim=False,
                proof_available=False,
                reason="A validated counterexample refutes the claim.",
            )
        ],
    )
    state = TaskState(original_problem=problem.original_text, problem_spec=problem)
    state.hypotheses.append(hypothesis)

    written = service.remember_successes(state)

    assert len(written) == 1
    match = store.search(
        StrategyMemoryQuery(
            text="find a composite odd number",
            verdicts=[ClaimVerdict.REFUTED],
            top_k=1,
        )
    )[0]
    assert match.record.claim_verdict == ClaimVerdict.REFUTED
    assert match.record.metadata["trusted_counterexample"] is True


class RoleAwareProvider:
    async def complete_text(self, prompt: str) -> str:
        return ""

    async def complete_json(self, prompt: str, schema):
        payload = json.loads(prompt)
        role = payload["input"]["generation_context"]["role"]
        if role == "falsifier":
            return schema.model_validate(
                {
                    "hypotheses": [
                        {
                            "claim": "invalid candidate",
                            "proposed_proof_route": "",
                            "unexpected": "forbidden",
                        }
                    ]
                }
            )
        return schema.model_validate(
            {
                "hypotheses": [
                    {
                        "claim": _problem().target_claim,
                        "assumptions": ["n is an integer"],
                        "expected_consequences": ["deterministic checks are requested"],
                        "proposed_proof_route": f"independent route for {role}",
                        "tests_to_run": ["bounded_integer_testing"],
                    }
                ]
            }
        )


def test_swarm_isolates_invalid_agent_and_pydantic_validates_candidates() -> None:
    swarm = HypothesisSwarm(
        RoleAwareProvider(),
        llm_enabled=True,
        agent_count=3,
        max_concurrent=2,
        hypotheses_per_agent=1,
    )

    hypotheses, summary = swarm.generate(_problem())

    assert len(hypotheses) == 3
    assert [hypothesis.id for hypothesis in hypotheses] == ["H1", "H2", "H3"]
    assert all(hypothesis.status == HypothesisStatus.PROPOSED for hypothesis in hypotheses)
    assert all(hypothesis.metadata["memory_is_evidence"] is False for hypothesis in hypotheses)
    falsifier = next(run for run in summary.agent_runs if run.role == "falsifier")
    assert falsifier.status.value == "fallback"
    assert falsifier.error is not None
    assert summary.completed_agents == 3


def test_arena_ranking_never_promotes_sampled_candidate_to_proven() -> None:
    sampled = Hypothesis(
        id="H1",
        claim="sampled candidate",
        domain=MathDomain.NUMBER_THEORY,
        status=HypothesisStatus.SUPPORTED,
        score_history=[0.9, 0.9, 0.9],
        evidence_count=3,
        verifier_results=[
            VerifierResult(
                id="V1",
                hypothesis_id="H1",
                level=VerificationLevel.SAMPLED_TESTS,
                supports_claim=True,
                reason="bounded samples",
            )
        ],
    )
    symbolic = Hypothesis(
        id="H2",
        claim="symbolic candidate",
        domain=MathDomain.NUMBER_THEORY,
        status=HypothesisStatus.SUPPORTED,
        score_history=[0.2, 0.2, 0.2],
        evidence_count=3,
        verifier_results=[
            VerifierResult(
                id="V2",
                hypothesis_id="H2",
                level=VerificationLevel.SYMBOLIC,
                supports_claim=True,
                reason="symbolic support, not formal proof",
            )
        ],
    )

    competition = EpistemicArena(min_evidence_for_deprecation=10).compete(
        [sampled, symbolic],
        round_index=0,
    )

    assert competition.leader_hypothesis_id in {"H1", "H2"}
    assert sampled.status != HypothesisStatus.PROVEN
    assert symbolic.status != HypothesisStatus.PROVEN
    assert all(
        standing.max_verification_level != VerificationLevel.FORMAL
        for standing in competition.standings
    )
    assert "does not assign truth" in competition.note


def test_agent_integrates_swarm_competition_and_reusable_memory() -> None:
    store = SQLiteStrategyMemory(":memory:")
    agent = MathResearchAgent(
        AgentConfig(
            swarm_enabled=True,
            swarm_agent_count=4,
            swarm_max_concurrent=2,
            strategy_memory_enabled=True,
        ),
        strategy_memory=store,
    )

    first = agent.run(_problem().original_text)
    second = agent.run(
        "Prove that k^3 - k is divisible by 6 for every integer k."
    )

    assert first.swarm_summary.enabled is True
    assert first.run_metrics.swarm_agents_run == 4
    assert first.competition_rounds
    assert first.run_metrics.memory_records_written >= 1
    assert second.memory_matches
    assert all(
        match.record.verification_level >= VerificationLevel.SYMBOLIC
        or match.record.claim_verdict == ClaimVerdict.REFUTED
        for match in second.memory_matches
    )
    assert agent.last_state is not None
    event_types = {event["event_type"] for event in agent.last_state.event_log}
    assert "hypothesis_swarm_completed" in event_types
    assert "hypothesis_competition_completed" in event_types
    assert "strategy_memory_recalled" in event_types
    assert "strategy_memory_written" in event_types
