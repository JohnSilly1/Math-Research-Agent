from __future__ import annotations

import hashlib
import time
from typing import Any

from math_research_agent.audit.hash_chain import AuditLogger, HashChainAuditLogger
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    FinalReport,
    Hypothesis,
    ProblemTaskKind,
    ProofSearchOutcome,
    ProofSearchSummary,
    HypothesisStatus,
    IterationRecord,
    RunStopReason,
    SemanticConventions,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.formal.checker import LeanProofChecker
from math_research_agent.formal.provider import FormalProver
from math_research_agent.formal.tool import FormalProofTool
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.telemetry import LLMUsageSnapshot
from math_research_agent.llm.schemas import (
    FailurePatternHint,
    HypothesisGenerationContext,
    MemoryStrategyHint,
)
from math_research_agent.math_tools.tool_registry import ToolRegistry
from math_research_agent.memory.embedding import EmbeddingProvider, build_embedding_provider
from math_research_agent.memory.negative_service import (
    FailureGeneralizer,
    NegativeKnowledgeService,
)
from math_research_agent.memory.protocols import NegativeKnowledgeMemory, StrategyMemory
from math_research_agent.memory.service import StrategyMemoryService
from math_research_agent.memory.sqlite_negative_store import SQLiteNegativeKnowledgeMemory
from math_research_agent.memory.sqlite_store import SQLiteStrategyMemory
from math_research_agent.math_tools.verifier import Verifier
from math_research_agent.proof_search.models import SearchLimits
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.service import ProofSearchService
from math_research_agent.proof_search.absence import InvariantMiner, ProofByAbsenceEngine
from math_research_agent.reports.markdown_report import MarkdownReportWriter
from math_research_agent.research.budget_allocator import BudgetAllocator
from math_research_agent.research.critic import Critic
from math_research_agent.research.epistemic_arena import EpistemicArena
from math_research_agent.research.experiment_runner import ExperimentRunner
from math_research_agent.research.candidate_identity import (
    candidate_identity_for_hypothesis,
    merge_semantic_hypotheses,
)
from math_research_agent.research.candidate_contradictions import CandidateContradictionPropagator
from math_research_agent.research.executable_frontier import evaluate_synthesis_frontier
from math_research_agent.research.hypothesis_engine import HypothesisEngine
from math_research_agent.research.hypothesis_swarm import HypothesisSwarm
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser
from math_research_agent.research.problem_analyzer import ProblemAnalyzer
from math_research_agent.research.strategy_selector import StrategySelector
from math_research_agent.research.verification_cascade import VerificationCascade


class MathResearchAgent:
    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        llm_provider: LLMProvider | None = None,
        formal_prover: FormalProver | None = None,
        lean_checker: LeanProofChecker | None = None,
        tool_registry: ToolRegistry | None = None,
        audit_logger: AuditLogger | None = None,
        strategy_memory: StrategyMemory | None = None,
        negative_knowledge_memory: NegativeKnowledgeMemory | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        failure_generalizer: FailureGeneralizer | None = None,
        proof_search_service: ProofSearchService | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.llm_provider = llm_provider
        self.problem_analyzer = ProblemAnalyzer(
            llm_provider,
            llm_enabled=self.config.llm_enabled,
        )
        self.strategy_selector = StrategySelector(
            llm_provider,
            llm_enabled=self.config.llm_enabled,
        )
        self.hypothesis_engine = HypothesisEngine(
            llm_provider,
            llm_enabled=self.config.llm_enabled,
            min_candidates=self.config.llm_hypothesis_min,
            max_candidates=self.config.llm_hypothesis_max,
        )
        provider_timeout = getattr(llm_provider, "timeout_seconds", 0.0)
        try:
            provider_timeout_seconds = max(0.0, float(provider_timeout))
        except (TypeError, ValueError):
            provider_timeout_seconds = 0.0
        # Swarm roles make exactly one provider call.  Invalid structured output fails closed
        # into deterministic recovery; per-role repair calls are intentionally disabled.
        # The outer deadline still waits for the one provider-bounded call so no background
        # thread can continue spending API budget after the agent moves on.
        effective_swarm_timeout = max(
            self.config.swarm_timeout_seconds,
            provider_timeout_seconds + 10.0 if provider_timeout_seconds else 0.0,
        )
        self.hypothesis_swarm = HypothesisSwarm(
            llm_provider,
            llm_enabled=self.config.llm_enabled,
            agent_count=self.config.swarm_agent_count,
            max_concurrent=self.config.swarm_max_concurrent,
            hypotheses_per_agent=self.config.swarm_hypotheses_per_agent,
            timeout_seconds=effective_swarm_timeout,
            reasoning_effort=self.config.swarm_reasoning_effort,
            max_candidates=self.config.swarm_max_candidates,
        )
        self.formal_tool = (
            FormalProofTool(formal_prover, lean_checker)
            if formal_prover is not None and lean_checker is not None
            else None
        )
        self.experiment_runner = ExperimentRunner(
            self.config,
            registry=tool_registry,
            formal_tool=self.formal_tool,
        )
        self.verifier = Verifier(
            symbolic_proof_sufficient=self.config.symbolic_proof_sufficient
        )
        self.epistemic_arena = EpistemicArena(
            base_margin=self.config.base_margin,
            decay_factor=self.config.decay_factor,
            min_evidence_for_deprecation=self.config.min_evidence_for_deprecation,
        )
        self.critic = Critic()
        self.budget_allocator = BudgetAllocator(self.config)
        self.proof_by_absence_engine = (
            ProofByAbsenceEngine(
                invariant_miner=InvariantMiner(
                    max_modulus=self.config.proof_by_absence_max_modulus,
                    max_substitutions=self.config.proof_by_absence_max_substitutions,
                ),
                llm_provider=self.llm_provider,
                attack_count=self.config.proof_by_absence_attack_count,
                llm_attacks_enabled=(
                    self.config.llm_enabled
                    and self.config.proof_by_absence_llm_attacks_enabled
                ),
                llm_reasoning_effort=self.config.proof_by_absence_llm_reasoning_effort,
                llm_max_tokens=self.config.proof_by_absence_llm_max_tokens,
                llm_timeout_seconds=self.config.proof_by_absence_llm_timeout_seconds,
                timeout_seconds=self.config.proof_by_absence_timeout_seconds,
                closure_backends_enabled=(
                    self.config.proof_by_absence_closure_backends_enabled
                ),
                groebner_enabled=self.config.proof_by_absence_groebner_enabled,
                smt_enabled=self.config.proof_by_absence_smt_enabled,
                solver_timeout_seconds=(
                    self.config.proof_by_absence_solver_timeout_seconds
                ),
            )
            if self.config.proof_by_absence_enabled
            else None
        )
        self.candidate_contradiction_propagator = CandidateContradictionPropagator()
        self.verification_cascade = VerificationCascade(
            self.config,
            runner=self.experiment_runner,
            verifier=self.verifier,
            critic=self.critic,
            allocator=self.budget_allocator,
            proof_by_absence_engine=self.proof_by_absence_engine,
            contradiction_propagator=self.candidate_contradiction_propagator,
        )
        self.personal_mathlib: PersonalMathlib | None = None
        if self.config.personal_mathlib_enabled:
            self.personal_mathlib = PersonalMathlib(self.config.personal_mathlib_path)
        self.proof_search_service = proof_search_service
        if self.proof_search_service is None and self.config.proof_search_enabled:
            self.proof_search_service = ProofSearchService(
                limits=SearchLimits(
                    max_iterations=self.config.proof_search_iterations,
                    max_nodes=self.config.proof_search_max_nodes,
                    max_edges=self.config.proof_search_max_edges,
                    max_depth=self.config.proof_search_max_depth,
                    timeout_seconds=self.config.proof_search_timeout_seconds,
                    max_actions_per_node=self.config.proof_search_max_actions_per_node,
                    c_puct=self.config.proof_search_c_puct,
                    discount=self.config.proof_search_discount,
                    random_seed=self.config.proof_search_random_seed,
                ),
                max_modulus=self.config.proof_search_max_modulus,
                mode=self.config.proof_search_mode,
                llm_provider=self.llm_provider,
                llm_sketch_enabled=(
                    self.config.llm_enabled
                    and self.config.proof_search_mode in {"hierarchical", "hierarchical-dual"}
                ),
                lemma_invention_enabled=self.config.proof_search_lemma_invention_enabled,
                max_sketch_revisions=self.config.proof_search_max_sketch_revisions,
                personal_mathlib=self.personal_mathlib,
                lemma_retrieval_enabled=self.config.proof_search_lemma_retrieval_enabled,
                lemma_retrieval_top_k=self.config.proof_search_lemma_retrieval_top_k,
                lemma_stress_testing_enabled=(
                    self.config.proof_search_lemma_stress_testing_enabled
                ),
                schema_guidance_enabled=self.config.proof_search_schema_guidance_enabled,
                schema_top_k=self.config.proof_search_schema_top_k,
            )
        self.report_writer = MarkdownReportWriter()
        self.audit_logger = audit_logger
        if self.audit_logger is None and self.config.audit_enabled:
            self.audit_logger = HashChainAuditLogger(
                self.config.audit_log_path,
                buffer_size=self.config.audit_buffer_size,
                fsync=self.config.audit_fsync,
            )
        # A Lean tactic-search prover can emit per-prefix training records and reuse
        # Lean-accepted personal lemmas. Wire these dependencies after both stores exist.
        if formal_prover is not None and hasattr(formal_prover, "audit_logger"):
            if getattr(formal_prover, "audit_logger", None) is None:
                setattr(formal_prover, "audit_logger", self.audit_logger)
        if formal_prover is not None and hasattr(formal_prover, "personal_mathlib"):
            if getattr(formal_prover, "personal_mathlib", None) is None:
                setattr(formal_prover, "personal_mathlib", self.personal_mathlib)
        resolved_embedding_provider = embedding_provider
        if (
            resolved_embedding_provider is None
            and (self.config.strategy_memory_enabled or self.config.negative_knowledge_enabled)
        ):
            resolved_embedding_provider = build_embedding_provider(
                self.config.memory_embedding_backend,
                model_name=self.config.memory_embedding_model,
            )
        self.strategy_memory_service: StrategyMemoryService | None = None
        if self.config.strategy_memory_enabled:
            memory_backend = strategy_memory or SQLiteStrategyMemory(
                self.config.strategy_memory_path,
                embedder=resolved_embedding_provider,
            )
            self.strategy_memory_service = StrategyMemoryService(
                memory_backend,
                top_k=self.config.strategy_memory_top_k,
                candidate_limit=self.config.strategy_memory_candidate_limit,
                min_similarity=self.config.strategy_memory_min_similarity,
                min_write_level=self.config.strategy_memory_min_write_level,
            )
        self.negative_knowledge_service: NegativeKnowledgeService | None = None
        if self.config.negative_knowledge_enabled:
            negative_backend = negative_knowledge_memory or SQLiteNegativeKnowledgeMemory(
                self.config.negative_knowledge_path,
                embedder=resolved_embedding_provider,
            )
            self.negative_knowledge_service = NegativeKnowledgeService(
                negative_backend,
                top_k=self.config.negative_knowledge_top_k,
                candidate_limit=self.config.negative_knowledge_candidate_limit,
                min_similarity=self.config.negative_knowledge_min_similarity,
                generalizer=failure_generalizer,
            )
        self.last_state: TaskState | None = None

    @property
    def formal_backend_available(self) -> bool:
        return self.config.formal_enabled and self.formal_tool is not None

    def run(
        self,
        problem_text: str,
        *,
        semantic_conventions: SemanticConventions | None = None,
        run_metadata: dict[str, Any] | None = None,
    ) -> FinalReport:
        started = time.perf_counter()
        stage_timings: dict[str, float] = {}
        llm_calls_before = self._llm_call_count()
        llm_usage_before = self._llm_usage_snapshot()
        state = TaskState(
            original_problem=problem_text,
            run_metadata=dict(run_metadata or {}),
        )
        if self.audit_logger is not None:
            state.attach_audit_logger(
                self.audit_logger,
                fail_closed=self.config.audit_fail_closed,
            )
        state.initialize_compute_budget(
            self.config.compute_budget_units,
            enabled=self.config.verification_cascade_enabled,
        )
        state.add_event(
            "agent_loop_started",
            {
                "problem_text": problem_text,
                "problem_digest": hashlib.sha256(problem_text.encode("utf-8")).hexdigest(),
                "run_metadata": dict(state.run_metadata),
            },
        )

        stage_started = time.perf_counter()
        state.problem_spec = self.problem_analyzer.analyze(
            problem_text,
            semantic_conventions=semantic_conventions,
        )
        stage_timings["problem_analysis"] = round(
            (time.perf_counter() - stage_started) * 1000,
            3,
        )
        if (
            self.formal_backend_available
            and "formal_proof" not in state.problem_spec.recommended_tools
        ):
            state.problem_spec.recommended_tools.append("formal_proof")
            state.add_event("formal_backend_registered", {"tool": "formal_proof"})
        elif self.config.formal_enabled and not self.formal_backend_available:
            state.add_event(
                "formal_backend_unavailable",
                {"reason": "FormalProver and LeanProofChecker must both be injected."},
            )
        state.add_event(
            "problem_analyzed",
            {
                "domain": state.problem_spec.domain.value,
                "target_claim": state.problem_spec.target_claim,
                "llm_fallback_error": self.problem_analyzer.last_llm_error,
            },
        )

        if self.strategy_memory_service is not None:
            stage_started = time.perf_counter()
            try:
                state.set_memory_matches(
                    self.strategy_memory_service.recall(state.problem_spec)
                )
            except Exception as exc:
                state.add_event(
                    "strategy_memory_error",
                    {"operation": "recall", "error": str(exc)},
                )
            stage_timings["strategy_memory_recall"] = round(
                (time.perf_counter() - stage_started) * 1000,
                3,
            )

        if self.negative_knowledge_service is not None:
            stage_started = time.perf_counter()
            try:
                state.set_failure_pattern_matches(
                    self.negative_knowledge_service.recall(state.problem_spec)
                )
            except Exception as exc:
                state.add_event(
                    "negative_knowledge_error",
                    {"operation": "recall", "error": str(exc)},
                )
            stage_timings["negative_memory_recall"] = round(
                (time.perf_counter() - stage_started) * 1000,
                3,
            )

        stage_started = time.perf_counter()
        state.strategies = self.strategy_selector.select(
            state.problem_spec,
            state.memory_matches,
            state.failure_pattern_matches,
        )
        state.add_event(
            "strategies_selected",
            {
                "strategy_count": len(state.strategies),
                "llm_fallback_error": self.strategy_selector.last_llm_error,
            },
        )
        stage_timings["strategy_selection"] = round(
            (time.perf_counter() - stage_started) * 1000,
            3,
        )

        stage_started = time.perf_counter()
        if self.config.swarm_enabled:
            initial_hypotheses, swarm_summary = self.hypothesis_swarm.generate(
                state.problem_spec,
                strategies=state.strategies,
                memory_matches=state.memory_matches,
                failure_matches=state.failure_pattern_matches,
            )
            state.set_swarm_summary(swarm_summary)
        else:
            generation_context = self._single_generation_context(state)
            initial_hypotheses = self.hypothesis_engine.generate(
                state.problem_spec,
                context=generation_context,
            )
        for hypothesis in initial_hypotheses:
            state.add_hypothesis(hypothesis)
        state.add_event(
            "hypotheses_generated",
            {
                "hypothesis_count": len(initial_hypotheses),
                "llm_fallback_error": self.hypothesis_engine.last_llm_error,
                "swarm_enabled": self.config.swarm_enabled,
                "swarm_errors": (
                    dict(self.hypothesis_swarm.last_errors)
                    if self.config.swarm_enabled
                    else {}
                ),
            },
        )
        stage_timings["hypothesis_generation"] = round(
            (time.perf_counter() - stage_started) * 1000,
            3,
        )

        if self.config.proof_search_enabled and self.proof_search_service is not None:
            stage_started = time.perf_counter()
            proof_target = self._proof_search_target(state.problem_spec, initial_hypotheses)
            if proof_target is not None:
                target_claim, target_hypothesis = proof_target
                summary, proof_experiment = self.proof_search_service.run(
                    target_claim,
                    hypothesis_id=target_hypothesis.id,
                )
                state.set_proof_search_summary(summary)
                for step in summary.steps:
                    state.add_event(
                        "proof_search_transition",
                        {
                            "episode_id": f"proof-search-{target_hypothesis.id}",
                            "index": step.index,
                            "state": step.source_state,
                            "action": step.action,
                            "legal_actions": step.legal_actions,
                            "next_state": step.target_state,
                            "verified": step.verified,
                            "outcome": step.outcome,
                            "terminal": step.outcome in {"proved", "refuted"},
                            "problem_digest": hashlib.sha256(
                                problem_text.encode("utf-8")
                            ).hexdigest(),
                            "benchmark_case_id": state.run_metadata.get("benchmark_case_id"),
                            "benchmark_source": state.run_metadata.get("benchmark_source"),
                            "benchmark_split": state.run_metadata.get("benchmark_split"),
                            "training_eligible": state.run_metadata.get("training_eligible"),
                            "development_regression": state.run_metadata.get(
                                "development_regression"
                            ),
                            "reward": (
                                1.0 if step.outcome in {"proved", "refuted"} else 0.0
                            ),
                        },
                    )
                if proof_experiment is not None:
                    state.add_experiment_result(proof_experiment)
            else:
                state.set_proof_search_summary(
                    ProofSearchSummary(
                        enabled=True,
                        supported=False,
                        mode=self.config.proof_search_mode,
                        outcome=ProofSearchOutcome.UNSUPPORTED,
                        reason=(
                            "The top-level task is answer synthesis. No typed local proof obligation "
                            "was available for the theorem-search adapter; concrete candidates are "
                            "routed to candidate falsification and symbolic-check adapters instead."
                        ),
                    )
                )
            stage_timings["proof_search"] = round(
                (time.perf_counter() - stage_started) * 1000,
                3,
            )

        current_hypotheses = initial_hypotheses
        iteration = 0
        stop_reason = RunStopReason.LINEAR_FALLBACK_COMPLETE
        verification_started = time.perf_counter()
        while True:
            state.add_event(
                "agent_iteration_started",
                {
                    "iteration": iteration,
                    "hypothesis_ids": [hypothesis.id for hypothesis in current_hypotheses],
                },
            )
            iteration_started = time.perf_counter()
            remaining_experiments = self.config.max_experiments - len(state.experiment_results)
            if remaining_experiments <= 0:
                stop_reason = RunStopReason.EXPERIMENT_BUDGET_EXHAUSTED
                break

            if self.config.verification_cascade_enabled:
                experiments, critic_report = self.verification_cascade.run_iteration(
                    state,
                    current_hypotheses,
                    iteration=iteration,
                    max_results=remaining_experiments,
                    formal_backend_available=self.formal_backend_available,
                )
            else:
                experiments = self.experiment_runner.run(
                    state,
                    current_hypotheses,
                    max_results=remaining_experiments,
                )
                for hypothesis in current_hypotheses:
                    if hypothesis.experiments:
                        state.add_verifier_result(self.verifier.verify(hypothesis))
                derived_results = self.candidate_contradiction_propagator.propagate(
                    state, current_hypotheses
                )
                for target_id in {item.hypothesis_id for item in derived_results}:
                    target = state.get_hypothesis(target_id)
                    if target is not None:
                        state.add_verifier_result(self.verifier.verify(target))
                if (
                    self.config.proof_by_absence_enabled
                    and self.proof_by_absence_engine is not None
                    and state.problem_spec is not None
                ):
                    for hypothesis in current_hypotheses:
                        if len(experiments) >= remaining_experiments:
                            break
                        if not self.proof_by_absence_engine.should_run(
                            state.problem_spec, hypothesis
                        ):
                            continue
                        summary, result = self.proof_by_absence_engine.run(
                            state.problem_spec, hypothesis
                        )
                        hypothesis.metadata["proof_by_absence_attempted"] = True
                        state.add_proof_by_absence_summary(summary)
                        state.add_experiment_result(result)
                        state.add_verifier_result(self.verifier.verify(hypothesis))
                        experiments.append(result)
                experiments.extend(derived_results)
                report_id = f"C{iteration + 1}"
                critic_report = self.critic.review(
                    state,
                    hypothesis_ids={hypothesis.id for hypothesis in current_hypotheses},
                    report_id=report_id,
                )

            self.epistemic_arena.update_statuses(state.hypotheses)
            state.add_critic_report(critic_report)
            self.epistemic_arena.update_statuses(state.hypotheses, state.critic_reports)
            state.add_competition_round(
                self.epistemic_arena.compete(
                    state.hypotheses,
                    round_index=iteration,
                    critic_reports=state.critic_reports,
                )
            )

            blocking_count = sum(issue.blocking for issue in critic_report.issues)
            state.iteration_records.append(
                IterationRecord(
                    iteration=iteration,
                    hypothesis_ids=[hypothesis.id for hypothesis in current_hypotheses],
                    experiment_ids=[experiment.id for experiment in experiments],
                    critic_report_id=critic_report.id,
                    blocking_issue_count=blocking_count,
                    elapsed_ms=round((time.perf_counter() - iteration_started) * 1000, 3),
                )
            )
            state.add_event(
                "agent_iteration_completed",
                {
                    "iteration": iteration,
                    "experiment_count": len(experiments),
                    "blocking_issue_count": blocking_count,
                },
            )

            stop_reason = self._stop_reason_after_iteration(
                state,
                current_hypotheses,
                blocking_count,
                iteration,
                started,
            )
            if stop_reason is not None:
                break

            contract = (
                state.problem_spec.research_contract
                if state.problem_spec is not None
                else None
            )
            if contract is not None and contract.requires_concrete_answer:
                frontier = evaluate_synthesis_frontier(current_hypotheses)
                state.add_event(
                    "executable_frontier_evaluated",
                    {
                        "iteration": iteration,
                        "saturated": frontier.saturated,
                        "reason": frontier.reason,
                        "pending_by_hypothesis": {
                            key: list(value)
                            for key, value in frontier.pending_by_hypothesis.items()
                        },
                        "attempted_by_hypothesis": {
                            key: list(value)
                            for key, value in frontier.attempted_by_hypothesis.items()
                        },
                    },
                )
                if frontier.saturated:
                    stop_reason = (
                        RunStopReason.UNSUPPORTED_CLAIM_FAMILY
                        if frontier.reason
                        == "no_compatible_verifier_adapter_for_typed_candidates"
                        else RunStopReason.EVIDENCE_FRONTIER_SATURATED
                    )
                    break

            revisions = self.hypothesis_engine.revise(
                state.problem_spec,
                current_hypotheses,
                critic_report,
                iteration=iteration + 1,
                first_id=len(state.hypotheses) + 1,
                context=self._single_generation_context(state),
            )
            revisions = self._remove_duplicate_revisions(state.hypotheses, revisions)
            if not revisions:
                stop_reason = (
                    RunStopReason.DUPLICATE_REVISION
                    if self.hypothesis_engine.llm_enabled
                    else RunStopReason.NO_REVISION_AVAILABLE
                )
                break
            for hypothesis in revisions:
                state.add_hypothesis(hypothesis)
            state.add_event(
                "hypotheses_revised",
                {
                    "iteration": iteration + 1,
                    "hypothesis_ids": [hypothesis.id for hypothesis in revisions],
                    "critic_report_id": critic_report.id,
                },
            )
            current_hypotheses = revisions
            iteration += 1
        stage_timings["verification_loop"] = round(
            (time.perf_counter() - verification_started) * 1000,
            3,
        )

        memory_record_ids: list[str] = []
        if self.strategy_memory_service is not None:
            stage_started = time.perf_counter()
            try:
                memory_record_ids = self.strategy_memory_service.remember_successes(state)
                state.add_event(
                    "strategy_memory_written",
                    {
                        "record_count": len(memory_record_ids),
                        "record_ids": memory_record_ids,
                    },
                )
            except Exception as exc:
                state.add_event(
                    "strategy_memory_error",
                    {"operation": "remember", "error": str(exc)},
                )
            stage_timings["strategy_memory_write"] = round(
                (time.perf_counter() - stage_started) * 1000,
                3,
            )

        negative_pattern_ids: list[str] = []
        if self.negative_knowledge_service is not None:
            stage_started = time.perf_counter()
            try:
                negative_pattern_ids = self.negative_knowledge_service.remember_failures(state)
                state.add_event(
                    "negative_knowledge_written",
                    {
                        "pattern_count": len(negative_pattern_ids),
                        "pattern_ids": negative_pattern_ids,
                    },
                )
            except Exception as exc:
                state.add_event(
                    "negative_knowledge_error",
                    {"operation": "remember", "error": str(exc)},
                )
            stage_timings["negative_memory_write"] = round(
                (time.perf_counter() - stage_started) * 1000,
                3,
            )

        state.run_metrics.iterations_completed = len(state.iteration_records)
        state.run_metrics.evidence_records = len(state.experiment_results)
        state.run_metrics.evidence_cache_hits = sum(
            result.output_data.get("_evidence_reused") is True
            for result in state.experiment_results
        )
        state.run_metrics.derived_evidence_results = sum(
            result.output_data.get("derived_evidence") is True
            for result in state.experiment_results
        )
        state.run_metrics.cross_candidate_refutations = sum(
            result.output_data.get("cross_candidate_contradiction") is True
            for result in state.experiment_results
        )
        state.run_metrics.experiments_run = (
            len(state.experiment_results)
            - state.run_metrics.evidence_cache_hits
            - state.run_metrics.derived_evidence_results
        )
        state.run_metrics.tool_calls = state.run_metrics.experiments_run
        state.run_metrics.semantic_candidates_merged = sum(
            int(hypothesis.metadata.get("semantic_duplicate_count", 0))
            for hypothesis in state.hypotheses
        )
        state.run_metrics.proof_by_absence_runs = len(state.proof_by_absence_summaries)
        state.run_metrics.proof_by_absence_invariants = sum(
            len(summary.invariants) for summary in state.proof_by_absence_summaries
        )
        state.run_metrics.proof_by_absence_attacks = sum(
            len(summary.attacks) for summary in state.proof_by_absence_summaries
        )
        state.run_metrics.proof_by_absence_closed = sum(
            summary.completeness_verified for summary in state.proof_by_absence_summaries
        )
        closure_backend_diagnostics = [
            diagnostic
            for summary in state.proof_by_absence_summaries
            for diagnostic in summary.closure_backend_diagnostics
        ]
        state.run_metrics.proof_by_absence_closure_backend_runs = len(
            closure_backend_diagnostics
        )
        state.run_metrics.proof_by_absence_closure_backend_closed = sum(
            diagnostic.status.value == "closed" and diagnostic.exact
            for diagnostic in closure_backend_diagnostics
        )
        state.run_metrics.proof_by_absence_closure_backend_timeouts = sum(
            diagnostic.status.value == "timeout"
            for diagnostic in closure_backend_diagnostics
        )
        state.run_metrics.proof_by_absence_closure_backend_errors = sum(
            diagnostic.status.value == "error"
            for diagnostic in closure_backend_diagnostics
        )
        state.run_metrics.proof_by_absence_closure_backend_unavailable = sum(
            diagnostic.status.value == "unavailable"
            for diagnostic in closure_backend_diagnostics
        )
        state.run_metrics.llm_calls = self._llm_call_count() - llm_calls_before
        llm_usage = self._llm_usage_snapshot().delta(llm_usage_before)
        state.run_metrics.llm_api_requests = llm_usage.api_requests
        state.run_metrics.llm_prompt_tokens = llm_usage.prompt_tokens
        state.run_metrics.llm_completion_tokens = llm_usage.completion_tokens
        state.run_metrics.llm_reasoning_tokens = llm_usage.reasoning_tokens
        state.run_metrics.llm_cached_prompt_tokens = llm_usage.cached_prompt_tokens
        state.run_metrics.llm_total_tokens = llm_usage.total_tokens
        if self.llm_provider is not None:
            provider_name = getattr(self.llm_provider, "name", None)
            model_name = getattr(self.llm_provider, "model", None)
            state.run_metrics.llm_provider_name = (
                str(provider_name) if provider_name is not None else type(self.llm_provider).__name__
            )
            state.run_metrics.llm_model = (
                str(model_name) if model_name is not None else None
            )
        state.run_metrics.swarm_agents_run = len(state.swarm_summary.agent_runs)
        state.run_metrics.memory_records_written = len(memory_record_ids)
        state.run_metrics.negative_patterns_written = len(negative_pattern_ids)
        state.run_metrics.compute_units_spent = state.compute_budget.spent_units
        state.run_metrics.stage_timings_ms = stage_timings
        state.run_metrics.elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        state.run_metrics.stop_reason = stop_reason
        state.add_event(
            "agent_loop_stopped",
            state.run_metrics.model_dump(mode="json"),
        )
        state.run_metrics.event_count = len(state.event_log)
        records = getattr(self.audit_logger, "records", ()) if self.audit_logger else ()
        state.run_metrics.audit_records_written = len(records)

        state.final_report = self.report_writer.build(state)
        state.add_event(
            "final_report_created",
            {
                "verification_level": int(state.final_report.verification_level),
                "claim_verdict": state.final_report.claim_verdict.value,
            },
        )
        flush = getattr(self.audit_logger, "flush", None)
        if callable(flush):
            try:
                flush()
            except Exception as exc:
                if self.config.audit_fail_closed:
                    raise
                state.event_log.append(
                    {
                        "timestamp": "audit-flush-error",
                        "event_type": "audit_flush_error",
                        "payload": {"error": str(exc)},
                    }
                )
        self.last_state = state
        return state.final_report

    @staticmethod
    def _proof_search_target(problem_spec, hypotheses: list[Hypothesis]) -> tuple[str, Hypothesis] | None:
        if not hypotheses:
            return None
        parser = ClaimParser()
        if problem_spec.task_kind in {ProblemTaskKind.PROVE, ProblemTaskKind.SOLVE_EQUATION}:
            return problem_spec.target_claim, hypotheses[0]
        for hypothesis in hypotheses:
            if hypothesis.metadata.get("candidate_executable") is not True:
                continue
            parsed = parser.parse(hypothesis.claim)
            if parsed.kind != ClaimKind.UNKNOWN:
                return hypothesis.claim, hypothesis
            proof_claims = hypothesis.metadata.get("proof_search_claims", [])
            if isinstance(proof_claims, list):
                for claim in proof_claims:
                    if isinstance(claim, str) and parser.parse(claim).kind != ClaimKind.UNKNOWN:
                        return claim, hypothesis
        return None

    def _single_generation_context(
        self,
        state: TaskState,
    ) -> HypothesisGenerationContext | None:
        if not state.memory_matches and not state.failure_pattern_matches:
            return None
        return HypothesisGenerationContext(
            agent_id="single-agent",
            role="memory_aware_direct",
            focus="Use recalled tactics as proposals and re-run deterministic verification.",
            strategy_hints=[
                f"{strategy.name}: {strategy.description}"
                for strategy in state.strategies
            ],
            memory_hints=[
                MemoryStrategyHint(
                    memory_id=match.record.id,
                    strategy_name=match.record.strategy_name,
                    strategy_description=match.record.strategy_description,
                    tools=match.record.tools,
                    verification_level=match.record.verification_level,
                    similarity=match.similarity,
                )
                for match in state.memory_matches
            ],
            negative_hints=[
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
                for match in state.failure_pattern_matches
            ],
        )

    def _stop_reason_after_iteration(
        self,
        state: TaskState,
        current_hypotheses: list[Hypothesis],
        blocking_count: int,
        iteration: int,
        started: float,
    ) -> RunStopReason | None:
        contract = (
            state.problem_spec.research_contract
            if state.problem_spec is not None
            else None
        )
        synthesis_task = bool(contract is not None and contract.requires_concrete_answer)
        # In theorem-proving mode one refuted hypothesis is the target claim. In synthesis mode
        # each hypothesis is only an answer candidate; refuting one must not refute the original
        # "find all"/optimization problem or terminate competing viable candidates.
        if not synthesis_task and any(
            hypothesis.status == HypothesisStatus.REFUTED
            for hypothesis in current_hypotheses
        ):
            return RunStopReason.CLAIM_REFUTED
        if any(
            result.level == VerificationLevel.FORMAL and result.proof_available
            for hypothesis in current_hypotheses
            for result in hypothesis.verifier_results
        ):
            return RunStopReason.FORMAL_PROOF_ACCEPTED
        if (
            self.config.verification_cascade_enabled
            and state.compute_budget.remaining_units == 0
        ):
            return RunStopReason.COMPUTE_BUDGET_EXHAUSTED
        if not self.config.iterative_refinement_enabled:
            return RunStopReason.LINEAR_FALLBACK_COMPLETE
        all_synthesis_candidates_refuted = bool(
            synthesis_task
            and current_hypotheses
            and all(
                hypothesis.status in {HypothesisStatus.REFUTED, HypothesisStatus.DEPRECATED}
                for hypothesis in current_hypotheses
            )
        )
        if blocking_count == 0 and not all_synthesis_candidates_refuted:
            return RunStopReason.NO_BLOCKING_ISSUES
        if iteration + 1 >= self.config.max_iterations:
            if current_hypotheses and all(
                hypothesis.metadata.get("candidate_executable") is False
                for hypothesis in current_hypotheses
            ):
                return RunStopReason.NO_EXECUTABLE_HYPOTHESIS
            if not any(hypothesis.experiments for hypothesis in current_hypotheses):
                return RunStopReason.ZERO_EVIDENCE
            return RunStopReason.MAX_ITERATIONS
        if len(state.experiment_results) >= self.config.max_experiments:
            return RunStopReason.EXPERIMENT_BUDGET_EXHAUSTED
        if time.perf_counter() - started >= self.config.max_run_seconds:
            return RunStopReason.TIME_BUDGET_EXHAUSTED
        return None

    @staticmethod
    def _remove_duplicate_revisions(
        existing: list[Hypothesis],
        revisions: list[Hypothesis],
    ) -> list[Hypothesis]:
        def fingerprint(hypothesis: Hypothesis) -> object:
            contract = hypothesis.metadata.get("research_contract")
            if isinstance(contract, dict) and contract.get("requires_concrete_answer") is True:
                identity, payload = candidate_identity_for_hypothesis(hypothesis)
                hypothesis.metadata.setdefault("candidate_identity", identity)
                hypothesis.metadata.setdefault("candidate_identity_payload", payload)
                return ("semantic_candidate", identity)
            return (
                " ".join(hypothesis.claim.lower().split()),
                " ".join(hypothesis.proposed_proof_route.lower().split()),
                tuple(hypothesis.tests_to_run),
            )

        by_identity: dict[object, Hypothesis] = {
            fingerprint(hypothesis): hypothesis for hypothesis in existing
        }
        unique: list[Hypothesis] = []
        for hypothesis in revisions:
            identity = fingerprint(hypothesis)
            prior = by_identity.get(identity)
            if prior is not None:
                contract = hypothesis.metadata.get("research_contract")
                if isinstance(contract, dict) and contract.get("requires_concrete_answer") is True:
                    merge_semantic_hypotheses(prior, hypothesis)
                continue
            by_identity[identity] = hypothesis
            unique.append(hypothesis)
        return unique

    def _llm_call_count(self) -> int:
        return (
            self.problem_analyzer.llm_calls
            + self.strategy_selector.llm_calls
            + self.hypothesis_engine.llm_calls
            + self.hypothesis_swarm.llm_calls
        )

    def _llm_usage_snapshot(self) -> LLMUsageSnapshot:
        snapshot = getattr(self.llm_provider, "usage_snapshot", None)
        if not callable(snapshot):
            return LLMUsageSnapshot()
        try:
            value = snapshot()
        except Exception:
            return LLMUsageSnapshot()
        return value if isinstance(value, LLMUsageSnapshot) else LLMUsageSnapshot()
