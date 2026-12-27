from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError, as_completed
from dataclasses import dataclass
from typing import Any

from math_research_agent.core.schemas import (
    FailurePatternMatch,
    Hypothesis,
    ProblemSpec,
    Strategy,
    StrategyMemoryMatch,
    SwarmAgentRun,
    SwarmAgentStatus,
    SwarmSummary,
)
from math_research_agent.llm.call_context import bind_llm_call_context
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.request_policy import LLMRequestPolicy, bind_llm_request_policy
from math_research_agent.llm.schemas import (
    FailurePatternHint,
    HypothesisGenerationContext,
    MemoryStrategyHint,
)
from math_research_agent.research.candidate_identity import (
    candidate_identity_for_hypothesis,
    merge_semantic_hypotheses,
)
from math_research_agent.research.claim_parser import ClaimParser
from math_research_agent.research.hypothesis_engine import HypothesisEngine


@dataclass(frozen=True, slots=True)
class _AgentSpec:
    agent_id: str
    role: str
    focus: str


class HypothesisSwarm:
    """
    Bounded hypothesis generator with isolated typed outputs.

    Agents propose candidates only. They never execute verifier policy and never assign truth.
    A shared LLM provider may be used concurrently only when the explicit swarm feature flag is
    enabled; providers that are not thread-safe should be wrapped or configured with
    ``max_concurrent=1``.
    """

    _roles: tuple[tuple[str, str], ...] = (
        ("direct", "Construct the shortest deterministic route matched to the parsed claim."),
        ("falsifier", "Search for counterexamples and hidden premise failures first."),
        ("symbolic", "Seek exact identities, factorizations, or algebraic reductions."),
        ("case_splitter", "Explore exhaustive residue classes or structural cases."),
        ("formalizer", "Prepare a route suitable for exact Lean translation and checking."),
        ("memory_analyst", "Adapt retrieved tactics while treating them as untrusted priors."),
        ("assumption_auditor", "Expose missing side conditions and alternative formulations."),
        ("independent", "Develop a materially different route from the other agents."),
    )

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        *,
        llm_enabled: bool = False,
        agent_count: int = 3,
        max_concurrent: int = 3,
        hypotheses_per_agent: int = 1,
        timeout_seconds: float = 60.0,
        reasoning_effort: str = "medium",
        max_candidates: int = 12,
        claim_parser: ClaimParser | None = None,
    ) -> None:
        if not 2 <= agent_count <= len(self._roles):
            raise ValueError(f"agent_count must be between 2 and {len(self._roles)}")
        if not 1 <= max_concurrent <= agent_count:
            raise ValueError("max_concurrent must satisfy 1 <= value <= agent_count")
        if not 1 <= hypotheses_per_agent <= 3:
            raise ValueError("hypotheses_per_agent must be between 1 and 3")
        if reasoning_effort not in {"inherit", "low", "medium", "high", "max"}:
            raise ValueError("unsupported swarm reasoning effort")
        self.llm_provider = llm_provider
        self.llm_enabled = llm_enabled
        self.agent_count = agent_count
        self.max_concurrent = max_concurrent
        self.hypotheses_per_agent = hypotheses_per_agent
        self.timeout_seconds = timeout_seconds
        self.reasoning_effort = reasoning_effort
        self.max_candidates = max_candidates
        self.claim_parser = claim_parser or ClaimParser()
        self.llm_calls = 0
        self.last_errors: dict[str, str] = {}
        self.last_summary = SwarmSummary(enabled=True, requested_agents=agent_count)
        self._activity_lock = threading.Lock()
        self._active_agents = 0
        self._max_concurrent_observed = 0

    def generate(
        self,
        problem: ProblemSpec,
        *,
        strategies: list[Strategy] | None = None,
        memory_matches: list[StrategyMemoryMatch] | None = None,
        failure_matches: list[FailurePatternMatch] | None = None,
    ) -> tuple[list[Hypothesis], SwarmSummary]:
        swarm_started = time.perf_counter()
        self.last_errors = {}
        with self._activity_lock:
            self._active_agents = 0
            self._max_concurrent_observed = 0
        specs = [
            _AgentSpec(agent_id=f"swarm-{index + 1}", role=role, focus=focus)
            for index, (role, focus) in enumerate(self._roles[: self.agent_count])
        ]
        contexts = [
            self._context_for(
                spec,
                strategies or [],
                memory_matches or [],
                failure_matches or [],
            )
            for spec in specs
        ]
        futures: dict[Future[tuple[list[Hypothesis], SwarmAgentRun]], _AgentSpec] = {}
        executor = ThreadPoolExecutor(
            max_workers=self.max_concurrent,
            thread_name_prefix="mra-hypothesis-swarm",
        )
        deadline = time.monotonic() + self.timeout_seconds
        for index, (spec, context) in enumerate(zip(specs, contexts, strict=True)):
            first_id = 1 + index * self.hypotheses_per_agent
            future = executor.submit(self._run_agent, problem, spec, context, first_id)
            futures[future] = spec

        hypotheses_by_agent: dict[str, list[Hypothesis]] = {}
        runs: list[SwarmAgentRun] = []
        pending = set(futures)
        deadline_exceeded = False
        late_completed_agents = 0

        def collect_result(
            future: Future[tuple[list[Hypothesis], SwarmAgentRun]],
            spec: _AgentSpec,
            *,
            completed_after_deadline: bool = False,
        ) -> None:
            nonlocal late_completed_agents
            try:
                hypotheses, run = future.result()
            except Exception as exc:  # defensive boundary around the whole sub-agent
                self.last_errors[spec.agent_id] = str(exc)
                hypotheses, run = self._deterministic_recovery(problem, spec, exc)
            if completed_after_deadline:
                late_completed_agents += 1
                deadline_note = (
                    f"Agent completed after the nominal swarm deadline "
                    f"({self.timeout_seconds:.3f}s); its result was retained and no "
                    "background API call was left running."
                )
                prior_error = run.error
                run = run.model_copy(
                    update={
                        "error": f"{prior_error}; {deadline_note}" if prior_error else deadline_note,
                    }
                )
            hypotheses_by_agent[spec.agent_id] = hypotheses
            runs.append(run)

        try:
            remaining = max(0.0, deadline - time.monotonic())
            for future in as_completed(futures, timeout=remaining):
                pending.discard(future)
                collect_result(future, futures[future])
        except TimeoutError:
            deadline_exceeded = True
        finally:
            # Python threads cannot be force-killed safely.  Returning while a synchronous SDK
            # request is still running leaks API cost into later stages.  Cancel queued work, but
            # join already-running workers and retain their eventual provider-bounded results.
            for future in list(pending):
                spec = futures[future]
                if future.cancel():
                    timeout_error = TimeoutError(
                        f"Swarm generation exceeded {self.timeout_seconds:.3f}s before "
                        "this agent started."
                    )
                    self.last_errors[spec.agent_id] = str(timeout_error)
                    fallback_hypotheses, fallback_run = self._deterministic_recovery(
                        problem,
                        spec,
                        timeout_error,
                    )
                    hypotheses_by_agent[spec.agent_id] = fallback_hypotheses
                    runs.append(
                        fallback_run.model_copy(
                            update={
                                "status": SwarmAgentStatus.FALLBACK,
                                "error": str(timeout_error),
                            }
                        )
                    )
                else:
                    collect_result(future, spec, completed_after_deadline=True)
            executor.shutdown(wait=True, cancel_futures=True)

        generated = [
            hypothesis
            for spec in specs
            for hypothesis in hypotheses_by_agent.get(spec.agent_id, [])
        ]
        generated_count = len(generated)
        unique = self._deduplicate_and_reindex(generated)
        if len(unique) < 2 and not (
            problem.research_contract is not None
            and problem.research_contract.requires_concrete_answer
        ):
            unique = self._ensure_minimum_diversity(problem, unique, specs, contexts)
        unique = unique[: self.max_candidates]
        runs = self._attach_final_ids(runs, unique)
        runs.sort(key=lambda run: run.agent_id)
        self.llm_calls += sum(run.llm_calls for run in runs)
        summary = SwarmSummary(
            enabled=True,
            requested_agents=self.agent_count,
            completed_agents=sum(
                run.status in {SwarmAgentStatus.COMPLETED, SwarmAgentStatus.FALLBACK}
                for run in runs
            ),
            generated_candidates=generated_count,
            deduplicated_candidates=len(unique),
            wall_time_ms=round((time.perf_counter() - swarm_started) * 1000, 3),
            max_concurrent_observed=self._max_concurrent_observed,
            timeout_seconds=self.timeout_seconds,
            deadline_exceeded=deadline_exceeded,
            late_completed_agents=late_completed_agents,
            background_calls_prevented=True,
            agent_runs=runs,
        )
        self.last_summary = summary
        return unique, summary

    def _run_agent(
        self,
        problem: ProblemSpec,
        spec: _AgentSpec,
        context: HypothesisGenerationContext,
        first_id: int,
    ) -> tuple[list[Hypothesis], SwarmAgentRun]:
        started = time.perf_counter()
        with self._activity_lock:
            self._active_agents += 1
            self._max_concurrent_observed = max(
                self._max_concurrent_observed,
                self._active_agents,
            )
        provider_records_before = {
            id(record) for record in self._provider_call_records()
        }
        worker_thread_id = threading.get_ident()
        try:
            engine = HypothesisEngine(
                self.llm_provider,
                llm_enabled=self.llm_enabled,
                min_candidates=self.hypotheses_per_agent,
                max_candidates=self.hypotheses_per_agent,
                claim_parser=self.claim_parser,
            )
            with bind_llm_call_context(spec.agent_id), bind_llm_request_policy(
                LLMRequestPolicy(
                    label="hypothesis_swarm",
                    reasoning_effort=(
                        None if self.reasoning_effort == "inherit" else self.reasoning_effort
                    ),
                )
            ):
                hypotheses = engine.generate(
                    problem,
                    context=context,
                    first_id=first_id,
                    source="swarm_llm",
                    allow_repair=False,
                )
            status = (
                SwarmAgentStatus.FALLBACK
                if engine.last_llm_error is not None or not self.llm_enabled
                else SwarmAgentStatus.COMPLETED
            )
            if engine.last_llm_error is not None:
                self.last_errors[spec.agent_id] = engine.last_llm_error
            diagnostics = self._provider_diagnostics(
                spec.agent_id,
                worker_thread_id,
                provider_records_before,
            )
            run = SwarmAgentRun(
                agent_id=spec.agent_id,
                role=spec.role,
                status=status,
                hypothesis_ids=[hypothesis.id for hypothesis in hypotheses],
                llm_calls=engine.llm_calls,
                validation_errors=list(engine.last_validation_errors),
                llm_diagnostics=diagnostics,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                error=engine.last_llm_error,
            )
            return hypotheses, run
        finally:
            with self._activity_lock:
                self._active_agents -= 1

    def _provider_call_records(self) -> tuple[Any, ...]:
        records = getattr(self.llm_provider, "call_records", ())
        try:
            return tuple(records)
        except TypeError:
            return ()

    def _provider_diagnostics(
        self,
        context_id: str,
        worker_thread_id: int,
        records_before: set[int],
    ) -> list[dict[str, Any]]:
        diagnostics: list[dict[str, Any]] = []
        for record in self._provider_call_records():
            if id(record) in records_before:
                continue
            record_context_id = getattr(record, "context_id", None)
            if record_context_id is not None:
                if record_context_id != context_id:
                    continue
            else:
                record_thread_id = getattr(record, "thread_id", None)
                if record_thread_id is not None and record_thread_id != worker_thread_id:
                    continue
                if record_thread_id is None and self.max_concurrent > 1:
                    # A concurrent shared provider needs an explicit logical context id;
                    # otherwise assigning the record to one role would invent provenance.
                    continue
            diagnostics.append(
                {
                    "context_id": getattr(record, "context_id", None),
                    "operation": getattr(record, "operation", None),
                    "answer_source": getattr(record, "answer_source", None),
                    "finish_reason": getattr(record, "finish_reason", None),
                    "content_chars": getattr(record, "content_chars", 0),
                    "reasoning_chars": getattr(record, "reasoning_chars", 0),
                    "token_exhausted": getattr(record, "token_exhausted", False),
                    "contract_validated": getattr(record, "contract_validated", False),
                    "total_tokens": getattr(record, "total_tokens", 0),
                    "latency_ms": getattr(record, "latency_ms", 0.0),
                    "response_digest": getattr(record, "response_digest", None),
                    "request_policy": getattr(record, "request_policy", None),
                    "reasoning_effort_used": getattr(record, "reasoning_effort_used", None),
                    "max_tokens_used": getattr(record, "max_tokens_used", 0),
                }
            )
        return diagnostics

    def _deterministic_recovery(
        self,
        problem: ProblemSpec,
        spec: _AgentSpec,
        exc: Exception,
    ) -> tuple[list[Hypothesis], SwarmAgentRun]:
        context = self._context_for(spec, [], [], [])
        engine = HypothesisEngine(
            llm_enabled=False,
            min_candidates=1,
            max_candidates=1,
            claim_parser=self.claim_parser,
        )
        hypotheses = engine.generate(problem, context=context, first_id=1)
        return hypotheses, SwarmAgentRun(
            agent_id=spec.agent_id,
            role=spec.role,
            status=SwarmAgentStatus.ERROR,
            hypothesis_ids=[hypothesis.id for hypothesis in hypotheses],
            duration_ms=0.0,
            error=str(exc),
        )

    def _context_for(
        self,
        spec: _AgentSpec,
        strategies: list[Strategy],
        memory_matches: list[StrategyMemoryMatch],
        failure_matches: list[FailurePatternMatch],
    ) -> HypothesisGenerationContext:
        memory_hints = [
            MemoryStrategyHint(
                memory_id=match.record.id,
                strategy_name=match.record.strategy_name,
                strategy_description=match.record.strategy_description,
                tools=match.record.tools,
                verification_level=match.record.verification_level,
                similarity=match.similarity,
            )
            for match in memory_matches
        ]
        negative_hints = [
            FailurePatternHint(
                pattern_id=match.pattern.id,
                claim_kind=match.pattern.claim_kind,
                attempted_strategy=match.pattern.attempted_strategy,
                failure_mode=match.pattern.failure_mode,
                critic_issue_type=match.pattern.critic_issue_type,
                tools_tried=match.pattern.tools_tried,
                why_it_failed=match.pattern.why_it_failed,
                avoidance_guidance=match.pattern.avoidance_guidance,
                similarity=match.similarity,
            )
            for match in failure_matches
        ]
        return HypothesisGenerationContext(
            agent_id=spec.agent_id,
            role=spec.role,
            focus=spec.focus,
            strategy_hints=[
                f"{strategy.name}: {strategy.description}; tools={','.join(strategy.tools)}"
                for strategy in strategies
            ],
            memory_hints=memory_hints,
            negative_hints=negative_hints,
        )

    @staticmethod
    def _fingerprint(hypothesis: Hypothesis) -> object:
        contract = hypothesis.metadata.get("research_contract")
        if isinstance(contract, dict) and contract.get("requires_concrete_answer") is True:
            candidate_key, candidate_payload = candidate_identity_for_hypothesis(hypothesis)
            hypothesis.metadata.setdefault("candidate_identity", candidate_key)
            hypothesis.metadata.setdefault("candidate_identity_payload", candidate_payload)
            return ("semantic_candidate", candidate_key)
        return (
            " ".join(hypothesis.claim.lower().split()),
            " ".join(hypothesis.proposed_proof_route.lower().split()),
            tuple(sorted(hypothesis.tests_to_run)),
        )

    def _deduplicate_and_reindex(self, hypotheses: list[Hypothesis]) -> list[Hypothesis]:
        by_identity: dict[object, Hypothesis] = {}
        order: list[object] = []
        for hypothesis in hypotheses:
            fingerprint = self._fingerprint(hypothesis)
            existing = by_identity.get(fingerprint)
            if existing is None:
                by_identity[fingerprint] = hypothesis
                order.append(fingerprint)
            else:
                merge_semantic_hypotheses(existing, hypothesis)
        unique = [by_identity[fingerprint] for fingerprint in order]
        return [
            hypothesis.model_copy(update={"id": f"H{index}"}, deep=True)
            for index, hypothesis in enumerate(unique, start=1)
        ]

    def _ensure_minimum_diversity(
        self,
        problem: ProblemSpec,
        hypotheses: list[Hypothesis],
        specs: list[_AgentSpec],
        contexts: list[HypothesisGenerationContext],
    ) -> list[Hypothesis]:
        result = list(hypotheses)
        seen = {self._fingerprint(hypothesis) for hypothesis in result}
        for spec, context in zip(specs, contexts, strict=True):
            engine = HypothesisEngine(
                llm_enabled=False,
                min_candidates=1,
                max_candidates=1,
                claim_parser=self.claim_parser,
            )
            candidate = engine.generate(problem, context=context, first_id=1)[0]
            fingerprint = self._fingerprint(candidate)
            if fingerprint in seen:
                continue
            candidate.metadata["swarm_recovery"] = True
            result.append(candidate)
            seen.add(fingerprint)
            if len(result) >= 2:
                break
        return [
            hypothesis.model_copy(update={"id": f"H{index}"}, deep=True)
            for index, hypothesis in enumerate(result, start=1)
        ]

    @staticmethod
    def _attach_final_ids(
        runs: list[SwarmAgentRun],
        hypotheses: list[Hypothesis],
    ) -> list[SwarmAgentRun]:
        ids_by_agent: dict[str, list[str]] = {}
        for hypothesis in hypotheses:
            raw_ids = hypothesis.metadata.get("swarm_agent_ids")
            agent_ids = list(raw_ids) if isinstance(raw_ids, list) else []
            direct_id = hypothesis.metadata.get("swarm_agent_id")
            if isinstance(direct_id, str) and direct_id not in agent_ids:
                agent_ids.append(direct_id)
            for agent_id in agent_ids:
                if isinstance(agent_id, str):
                    ids_by_agent.setdefault(agent_id, []).append(hypothesis.id)
        return [
            run.model_copy(update={"hypothesis_ids": ids_by_agent.get(run.agent_id, [])})
            for run in runs
        ]
