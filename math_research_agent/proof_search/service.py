from __future__ import annotations

from dataclasses import dataclass

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    ProofSearchMode,
    ProofSearchOutcome,
    ProofSearchStep,
    ProofSearchSubgoalSummary,
    ProofSearchSummary,
    VerificationLevel,
)
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.proof_search.divisibility import DivisibilityProofEnvironment
from math_research_agent.proof_search.dual import (
    DualOutcome,
    DualProofSearch,
    DualSearchLimits,
)
from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.hierarchical import (
    DefaultSubgoalEnvironmentResolver,
    HierarchicalProofSearch,
    HierarchicalSearchResult,
    LLMSketchGenerator,
    RuleBasedSketchGenerator,
)
from math_research_agent.proof_search.lemmas import AbductiveLemmaGenerator
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.knowledge import canonical_lemma_key
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib, ProofCompressor
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.retrieval import LemmaActionEnvironment, LemmaRetriever
from math_research_agent.proof_search.schemas import (
    ProofSchemaMiner,
    ProofSchemaRetriever,
    SchemaAwareSketchGenerator,
    SchemaGuidedEnvironment,
)
from math_research_agent.proof_search.stress import LemmaStressTester
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


@dataclass(slots=True)
class ProofSearchService:
    limits: SearchLimits
    max_modulus: int = 128
    mode: ProofSearchMode | str = ProofSearchMode.SINGLE
    llm_provider: LLMProvider | None = None
    llm_sketch_enabled: bool = False
    lemma_invention_enabled: bool = False
    max_sketch_revisions: int = 1
    personal_mathlib: PersonalMathlib | None = None
    lemma_retrieval_enabled: bool = True
    lemma_retrieval_top_k: int = 4
    lemma_stress_testing_enabled: bool = True
    schema_guidance_enabled: bool = True
    schema_top_k: int = 4

    def run(
        self,
        claim: str,
        *,
        hypothesis_id: str,
    ) -> tuple[ProofSearchSummary, ExperimentResult | None]:
        parsed = ClaimParser().parse(claim)
        mode = ProofSearchMode(self.mode)
        if parsed.kind != ClaimKind.DIVISIBILITY:
            return (
                ProofSearchSummary(
                    enabled=True,
                    supported=False,
                    mode=mode,
                    outcome=ProofSearchOutcome.UNSUPPORTED,
                    reason=f"No proof-search environment for claim kind {parsed.kind.value}.",
                ),
                None,
            )
        try:
            if mode == ProofSearchMode.SINGLE:
                summary, outcome, certificate = self._run_single(claim, parsed)
            elif mode == ProofSearchMode.DUAL:
                summary, outcome, certificate = self._run_dual(claim, parsed)
            else:
                summary, outcome, certificate = self._run_hierarchical(
                    claim,
                    dual=(mode == ProofSearchMode.HIERARCHICAL_DUAL),
                )
        except Exception as exc:
            return (
                ProofSearchSummary(
                    enabled=True,
                    supported=True,
                    mode=mode,
                    outcome=ProofSearchOutcome.ERROR,
                    reason=f"{type(exc).__name__}: {exc}",
                ),
                None,
            )

        experiment = self._experiment_from_result(
            outcome,
            claim=claim,
            hypothesis_id=hypothesis_id,
            parsed_claim=parsed.model_dump(mode="json"),
            certificate=certificate,
            summary=summary,
        )
        return summary, experiment

    def _run_single(self, claim: str, parsed: object) -> tuple[ProofSearchSummary, SearchOutcome, dict[str, object]]:
        environment = DivisibilityProofEnvironment(parsed, max_modulus=self.max_modulus)  # type: ignore[arg-type]
        environment = self._decorate_environment(environment, claim)
        result = ProofMCTS(environment, self.limits).search()
        certificate = result.best_path[-1].certificate if result.best_path else {}
        writes = self._persist_search(claim, result)
        summary = ProofSearchSummary(
            enabled=True,
            supported=True,
            mode=ProofSearchMode.SINGLE,
            outcome=_summary_outcome(result.outcome),
            iterations=result.iterations,
            node_count=len(result.dag.nodes),
            edge_count=len(result.dag.edges),
            elapsed_ms=result.elapsed_ms,
            steps=_steps_from_result(result),
            certificate=certificate,
            personal_mathlib_writes=writes,
            reason=result.reason,
        )
        return summary, result.outcome, dict(certificate)

    def _run_dual(self, claim: str, parsed: object) -> tuple[ProofSearchSummary, SearchOutcome, dict[str, object]]:
        proof_environment = DivisibilityProofEnvironment(parsed, max_modulus=self.max_modulus)  # type: ignore[arg-type]
        proof_environment = self._decorate_environment(proof_environment, claim)
        refutation_environment = DivisibilityRefutationEnvironment(
            parsed,  # type: ignore[arg-type]
            max_modulus=self.max_modulus,
        )
        dual = DualProofSearch(
            proof_environment,
            refutation_environment,
            search_limits=self.limits,
            dual_limits=DualSearchLimits(
                max_total_iterations=max(2, self.limits.max_iterations * 2),
                timeout_seconds=max(1.0, self.limits.timeout_seconds * 2),
            ),
        ).search()
        if dual.outcome == DualOutcome.PROVED:
            outcome = SearchOutcome.PROVED
            selected = dual.proof_result
        elif dual.outcome == DualOutcome.REFUTED:
            outcome = SearchOutcome.REFUTED
            selected = dual.refutation_result
        elif dual.outcome == DualOutcome.TIMEOUT:
            outcome = SearchOutcome.TIMEOUT
            selected = dual.proof_result
        elif dual.outcome == DualOutcome.ERROR:
            outcome = SearchOutcome.ERROR
            selected = dual.proof_result
        else:
            outcome = SearchOutcome.BUDGET_EXHAUSTED
            selected = dual.proof_result
        certificate = selected.best_path[-1].certificate if selected.best_path else {}
        writes = self._persist_search(claim, selected)
        summary = ProofSearchSummary(
            enabled=True,
            supported=True,
            mode=ProofSearchMode.DUAL,
            outcome=_summary_outcome(outcome),
            iterations=dual.proof_result.iterations,
            node_count=len(dual.proof_result.dag.nodes),
            edge_count=len(dual.proof_result.dag.edges),
            refutation_iterations=dual.refutation_result.iterations,
            refutation_node_count=len(dual.refutation_result.dag.nodes),
            refutation_edge_count=len(dual.refutation_result.dag.edges),
            elapsed_ms=dual.elapsed_ms,
            steps=_steps_from_result(selected),
            killed_proof_node_count=len(dual.killed_proof_nodes),
            exchange_events=dual.exchange_events,
            certificate=certificate,
            personal_mathlib_writes=writes,
            reason=dual.reason,
        )
        return summary, outcome, dict(certificate)

    def _run_hierarchical(
        self,
        claim: str,
        *,
        dual: bool,
    ) -> tuple[ProofSearchSummary, SearchOutcome, dict[str, object]]:
        resolver = DefaultSubgoalEnvironmentResolver(
            max_modulus=self.max_modulus,
            environment_decorator=self._decorate_environment,
        )
        fallback_sketch = RuleBasedSketchGenerator()
        if self.llm_sketch_enabled and self.llm_provider is not None:
            if self.personal_mathlib is not None and self.schema_guidance_enabled:
                sketch_generator = SchemaAwareSketchGenerator(
                    self.llm_provider,
                    ProofSchemaRetriever(self.personal_mathlib, top_k=self.schema_top_k),
                    fallback=fallback_sketch,
                )
            else:
                sketch_generator = LLMSketchGenerator(
                    self.llm_provider,
                    fallback=fallback_sketch,
                )
        else:
            sketch_generator = fallback_sketch
        lemma_generator = None
        if self.lemma_invention_enabled:
            stress_tester = None
            if self.lemma_stress_testing_enabled:
                plain_resolver = DefaultSubgoalEnvironmentResolver(max_modulus=self.max_modulus)

                def refutation_resolver(statement: str):
                    parsed_statement = ClaimParser().parse(statement)
                    if parsed_statement.kind != ClaimKind.DIVISIBILITY:
                        return None
                    try:
                        return DivisibilityRefutationEnvironment(
                            parsed_statement,
                            max_modulus=self.max_modulus,
                        )
                    except ValueError:
                        return None

                stress_tester = LemmaStressTester(
                    proof_resolver=plain_resolver,
                    refutation_resolver=refutation_resolver,
                    library=self.personal_mathlib,
                    proof_limits=self.limits,
                    refutation_limits=SearchLimits(
                        max_iterations=min(50, self.limits.max_iterations),
                        max_nodes=self.limits.max_nodes,
                        max_edges=self.limits.max_edges,
                        max_depth=self.limits.max_depth,
                        timeout_seconds=min(5.0, self.limits.timeout_seconds),
                        max_actions_per_node=self.limits.max_actions_per_node,
                        c_puct=self.limits.c_puct,
                        discount=self.limits.discount,
                        random_seed=self.limits.random_seed,
                    ),
                )
            lemma_generator = AbductiveLemmaGenerator(
                resolver=resolver,
                limits=self.limits,
                llm_provider=self.llm_provider,
                llm_enabled=self.llm_provider is not None,
                stress_tester=stress_tester,
            )
        result = HierarchicalProofSearch(
            sketch_generator=sketch_generator,
            resolver=resolver,
            search_limits=self.limits,
            max_revisions=self.max_sketch_revisions,
            dual_search=dual,
            lemma_generator=lemma_generator,
        ).solve(claim)
        summary = self._summary_from_hierarchical(result, dual=dual)
        writes = self._persist_hierarchical(claim, result)
        summary = summary.model_copy(update={"personal_mathlib_writes": writes})
        return summary, result.outcome, dict(result.final_certificate)

    def _decorate_environment(self, environment, statement: str):
        decorated = environment
        if self.personal_mathlib is not None and self.lemma_retrieval_enabled:
            decorated = LemmaActionEnvironment(
                decorated,
                LemmaRetriever(
                    self.personal_mathlib,
                    top_k=self.lemma_retrieval_top_k,
                ),
            )
        if self.personal_mathlib is not None and self.schema_guidance_enabled:
            schemas = ProofSchemaRetriever(
                self.personal_mathlib,
                top_k=self.schema_top_k,
            ).retrieve(statement)
            if schemas:
                decorated = SchemaGuidedEnvironment(decorated, schemas)
        return decorated

    def _summary_from_hierarchical(
        self,
        result: HierarchicalSearchResult,
        *,
        dual: bool,
    ) -> ProofSearchSummary:
        steps: list[ProofSearchStep] = []
        subgoals: list[ProofSearchSubgoalSummary] = []
        total_iterations = 0
        total_nodes = 0
        total_edges = 0
        ref_iterations = 0
        ref_nodes = 0
        ref_edges = 0
        exchange_events: list[dict[str, object]] = []
        killed_count = 0
        index = 0
        for subresult in result.subgoal_results:
            search = subresult.search_result
            if search is not None:
                local_steps = _steps_from_result(search, start_index=index)
                steps.extend(local_steps)
                index += len(local_steps)
                total_iterations += search.iterations
                total_nodes += len(search.dag.nodes)
                total_edges += len(search.dag.edges)
            dual_metadata = subresult.dual_metadata
            ref_iterations += int(dual_metadata.get("refutation_iterations", 0))
            ref_nodes += int(dual_metadata.get("refutation_node_count", 0))
            ref_edges += int(dual_metadata.get("refutation_edge_count", 0))
            raw_events = dual_metadata.get("exchange_events", [])
            if isinstance(raw_events, list):
                exchange_events.extend(item for item in raw_events if isinstance(item, dict))
            raw_killed = dual_metadata.get("killed_proof_nodes", [])
            if isinstance(raw_killed, list):
                killed_count += len(raw_killed)
            subgoals.append(
                ProofSearchSubgoalSummary(
                    id=subresult.subgoal.id,
                    statement=subresult.subgoal.statement,
                    dependencies=subresult.subgoal.dependencies,
                    required=subresult.subgoal.required,
                    invented=subresult.subgoal.invented,
                    outcome=subresult.outcome.value,
                    iterations=(search.iterations if search is not None else 0),
                    node_count=(len(search.dag.nodes) if search is not None else 0),
                    edge_count=(len(search.dag.edges) if search is not None else 0),
                    reason=subresult.reason,
                    certificate=subresult.certificate,
                    dual_metadata=subresult.dual_metadata,
                )
            )
        return ProofSearchSummary(
            enabled=True,
            supported=True,
            mode=(
                ProofSearchMode.HIERARCHICAL_DUAL
                if dual
                else ProofSearchMode.HIERARCHICAL
            ),
            outcome=_summary_outcome(result.outcome),
            iterations=total_iterations,
            node_count=total_nodes,
            edge_count=total_edges,
            refutation_iterations=ref_iterations,
            refutation_node_count=ref_nodes,
            refutation_edge_count=ref_edges,
            elapsed_ms=result.elapsed_ms,
            steps=steps,
            subgoals=subgoals,
            revisions=result.revisions,
            invented_lemma_count=len(result.invented_lemmas),
            admitted_invented_lemma_count=sum(
                1 for item in result.invented_lemmas if item.admitted
            ),
            killed_proof_node_count=killed_count,
            exchange_events=exchange_events,
            certificate=result.final_certificate,
            reason=result.reason,
        )

    def _persist_search(self, claim: str, result: SearchResult) -> int:
        if self.personal_mathlib is None:
            return 0
        writes = 0
        trace_id = self.personal_mathlib.record_search_trace(problem=claim, result=result)
        self._refresh_schemas()
        key = canonical_lemma_key(claim)
        existing = self.personal_mathlib.get(key)
        lemma = ProofCompressor(self.personal_mathlib).extract_terminal_lemma(
            problem=claim,
            result=result,
            run_id=trace_id,
        )
        if lemma is not None and (
            existing is None or existing.verification_level < lemma.verification_level
        ):
            writes += 1
        return writes

    def _persist_hierarchical(self, claim: str, result: HierarchicalSearchResult) -> int:
        if self.personal_mathlib is None:
            return 0
        writes = 0
        for subresult in result.subgoal_results:
            if subresult.search_result is None:
                continue
            trace_id = self.personal_mathlib.record_search_trace(
                problem=subresult.subgoal.statement,
                result=subresult.search_result,
            )
            self._refresh_schemas()
            key = canonical_lemma_key(subresult.subgoal.statement)
            existing = self.personal_mathlib.get(key)
            lemma = ProofCompressor(self.personal_mathlib).extract_terminal_lemma(
                problem=subresult.subgoal.statement,
                result=subresult.search_result,
                run_id=trace_id,
            )
            if lemma is not None and (
                existing is None or existing.verification_level < lemma.verification_level
            ):
                writes += 1
        if result.outcome == SearchOutcome.PROVED and result.final_certificate:
            try:
                key = canonical_lemma_key(claim)
                existing = self.personal_mathlib.get(key)
                lemma = self.personal_mathlib.add_symbolic_lemma(
                    statement=claim,
                    certificate=result.final_certificate,
                    source_problem=claim,
                )
                if existing is None or existing.verification_level < lemma.verification_level:
                    writes += 1
            except ValueError:
                pass
        return writes

    def _refresh_schemas(self) -> None:
        if self.personal_mathlib is None or not self.schema_guidance_enabled:
            return
        ProofSchemaMiner(self.personal_mathlib).mine(
            min_occurrences=3,
            min_distinct_problems=3,
            min_steps=2,
            max_steps=12,
            persist=True,
        )

    @staticmethod
    def _experiment_from_result(
        outcome: SearchOutcome,
        *,
        claim: str,
        hypothesis_id: str,
        parsed_claim: dict[str, object],
        certificate: dict[str, object],
        summary: ProofSearchSummary,
    ) -> ExperimentResult | None:
        common = {
            "id": f"E-{hypothesis_id}-proof-dag-search",
            "hypothesis_id": hypothesis_id,
            "tool_name": "proof_dag_search",
            "input_data": {"claim": claim, "mode": summary.mode.value},
            "output_data": {
                "parsed_claim": parsed_claim,
                "proof_search": summary.model_dump(mode="json"),
                **certificate,
            },
        }
        if outcome == SearchOutcome.PROVED:
            return ExperimentResult(
                **common,
                status=ExperimentStatus.SYMBOLIC_SUPPORT,
                score_delta=0.70,
                verification_level=VerificationLevel.SYMBOLIC,
                notes=(
                    "A deterministic proof-state environment verified and, when hierarchical, "
                    "composed every required certificate. This is symbolic evidence, not a "
                    "Lean-accepted formal proof."
                ),
            )
        if outcome == SearchOutcome.REFUTED:
            counterexample = certificate.get("counterexample")
            return ExperimentResult(
                **common,
                status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
                score_delta=-1.0,
                verification_level=VerificationLevel.BOUNDED_EXHAUSTIVE,
                counterexample=(counterexample if isinstance(counterexample, dict) else None),
                notes="A deterministic search found and validated a counterexample.",
            )
        if outcome in {SearchOutcome.ERROR, SearchOutcome.TIMEOUT}:
            return ExperimentResult(
                **common,
                status=ExperimentStatus.ERROR,
                verification_level=VerificationLevel.UNCHECKED,
                error=summary.reason,
                notes="Proof search failed without changing the claim verdict.",
            )
        return None


def _summary_outcome(outcome: SearchOutcome) -> ProofSearchOutcome:
    return {
        SearchOutcome.PROVED: ProofSearchOutcome.SYMBOLIC_PROOF,
        SearchOutcome.REFUTED: ProofSearchOutcome.COUNTEREXAMPLE,
        SearchOutcome.BUDGET_EXHAUSTED: ProofSearchOutcome.BUDGET_EXHAUSTED,
        SearchOutcome.TIMEOUT: ProofSearchOutcome.TIMEOUT,
        SearchOutcome.UNSUPPORTED: ProofSearchOutcome.UNSUPPORTED,
        SearchOutcome.ERROR: ProofSearchOutcome.ERROR,
        SearchOutcome.DEAD_END: ProofSearchOutcome.DEAD_END,
        SearchOutcome.OPEN: ProofSearchOutcome.OPEN,
    }[outcome]


def _steps_from_result(result: SearchResult, *, start_index: int = 0) -> list[ProofSearchStep]:
    return [
        ProofSearchStep(
            index=start_index + index,
            action=edge.action.key,
            label=edge.action.label,
            legal_actions=[
                result.dag.edges[edge_id].action.key
                for edge_id in result.dag.nodes[edge.source_id].outgoing_edge_ids
            ],
            source_state=result.dag.nodes[edge.source_id].state.description,
            target_state=result.dag.nodes[edge.target_id].state.description,
            verified=edge.verified,
            outcome=edge.outcome.value,
            reason=edge.reason,
        )
        for index, edge in enumerate(result.best_path)
    ]
