from __future__ import annotations

import hashlib

from math_research_agent.core.schemas import (
    ClaimVerdict,
    Hypothesis,
    HypothesisStatus,
    ProblemSpec,
    StrategyMemoryMatch,
    StrategyMemoryRecord,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.memory.protocols import StrategyMemory
from math_research_agent.memory.schemas import StrategyMemoryQuery
from math_research_agent.research.claim_parser import parsed_claim_from_metadata


class StrategyMemoryService:
    """Policy layer that keeps retrieved tactics separate from verifier evidence."""

    def __init__(
        self,
        memory: StrategyMemory,
        *,
        top_k: int = 5,
        candidate_limit: int = 500,
        min_similarity: float = 0.0,
        min_write_level: VerificationLevel = VerificationLevel.SYMBOLIC,
    ) -> None:
        self.memory = memory
        self.top_k = top_k
        self.candidate_limit = candidate_limit
        self.min_similarity = min_similarity
        self.min_write_level = min_write_level

    def recall(self, problem: ProblemSpec) -> list[StrategyMemoryMatch]:
        return self.memory.search(
            StrategyMemoryQuery(
                text="\n".join([problem.original_text, problem.target_claim]),
                domain=problem.domain,
                verdicts=[ClaimVerdict.SUPPORTED, ClaimVerdict.PROVEN, ClaimVerdict.REFUTED],
                top_k=self.top_k,
                candidate_limit=self.candidate_limit,
                min_similarity=self.min_similarity,
            )
        )

    def remember_successes(self, state: TaskState) -> list[str]:
        if state.problem_spec is None:
            return []
        records: list[StrategyMemoryRecord] = []
        for hypothesis in state.hypotheses:
            record = self._record_for_hypothesis(state, hypothesis)
            if record is None:
                continue
            records.append(record)
        if not records:
            return []
        remember_many = getattr(self.memory, "remember_many", None)
        if callable(remember_many):
            return list(remember_many(records))
        return [self.memory.remember(record) for record in records]

    def _record_for_hypothesis(
        self,
        state: TaskState,
        hypothesis: Hypothesis,
    ) -> StrategyMemoryRecord | None:
        max_level = max(
            (result.level for result in hypothesis.verifier_results),
            default=VerificationLevel.UNCHECKED,
        )
        trusted_counterexample = self._has_trusted_counterexample(hypothesis)
        if hypothesis.status == HypothesisStatus.PROVEN:
            verdict = ClaimVerdict.PROVEN
        elif hypothesis.status == HypothesisStatus.REFUTED and trusted_counterexample:
            verdict = ClaimVerdict.REFUTED
        elif hypothesis.status == HypothesisStatus.SUPPORTED and max_level >= self.min_write_level:
            verdict = ClaimVerdict.SUPPORTED
        else:
            return None

        route = hypothesis.proposed_proof_route.strip() or "deterministic verification route"
        tools = list(dict.fromkeys(hypothesis.tests_to_run))
        parsed = parsed_claim_from_metadata(hypothesis.metadata)
        claim_kind = parsed.kind.value if parsed is not None else "unknown"
        fingerprint = "|".join(
            [
                state.problem_spec.domain.value,
                hypothesis.claim,
                route,
                ",".join(sorted(tools)),
                verdict.value,
                str(int(max_level)),
            ]
        )
        record_id = "SM-" + hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:24]
        return StrategyMemoryRecord(
            id=record_id,
            problem_text=state.original_problem,
            claim=hypothesis.claim,
            domain=state.problem_spec.domain,
            strategy_name=route,
            strategy_description=(
                f"Research route used for hypothesis {hypothesis.id}; retained only after "
                f"deterministic verification or a gatekeeper-validated counterexample."
            ),
            tools=tools,
            verification_level=max_level,
            claim_verdict=verdict,
            tags=[state.problem_spec.domain.value, claim_kind, *tools],
            source_hypothesis_id=hypothesis.id,
            metadata={
                "claim_kind": claim_kind,
                "experiment_ids": [experiment.id for experiment in hypothesis.experiments],
                "verifier_result_ids": [result.id for result in hypothesis.verifier_results],
                "retrieved_memory_is_evidence": False,
                "trusted_counterexample": trusted_counterexample,
            },
        )

    @staticmethod
    def _has_trusted_counterexample(hypothesis: Hypothesis) -> bool:
        parsed = parsed_claim_from_metadata(hypothesis.metadata)
        return any(
            is_any_trusted_counterexample(parsed, experiment)
            for experiment in hypothesis.experiments
        )
