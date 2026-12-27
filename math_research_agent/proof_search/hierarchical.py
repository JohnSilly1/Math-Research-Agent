from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import sympy as sp
from pydantic import Field, model_validator

from math_research_agent.core.schemas import StrictBaseModel
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.sync import run_sync
from math_research_agent.proof_search.divisibility import DivisibilityProofEnvironment
from math_research_agent.proof_search.dual import DualOutcome, DualProofSearch, DualSearchLimits
from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.lemmas import AbductiveLemmaGenerator, LemmaVerification
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.protocols import ProofSearchEnvironment
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.symbolic_environments import (
    CompositionDependency,
    DivisibilityCompositionEnvironment,
    PolynomialIdentityEnvironment,
)
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


class SketchSubgoal(StrictBaseModel):
    id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    kind: str = "claim"
    required: bool = True
    invented: bool = False
    rationale: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProofSketch(StrictBaseModel):
    id: str = Field(min_length=1)
    problem: str = Field(min_length=1)
    subgoals: list[SketchSubgoal] = Field(min_length=1, max_length=64)
    final_subgoal_id: str = Field(min_length=1)
    revision: int = Field(default=0, ge=0)
    rationale: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_graph(self) -> "ProofSketch":
        ids = [item.id for item in self.subgoals]
        if len(ids) != len(set(ids)):
            raise ValueError("Sketch subgoal ids must be unique.")
        id_set = set(ids)
        if self.final_subgoal_id not in id_set:
            raise ValueError("final_subgoal_id must reference a subgoal.")
        for item in self.subgoals:
            missing = set(item.dependencies) - id_set
            if missing:
                raise ValueError(f"Subgoal {item.id!r} has missing dependencies: {sorted(missing)}")
            if item.id in item.dependencies:
                raise ValueError(f"Subgoal {item.id!r} cannot depend on itself.")
        topological_subgoals(self)
        return self


class SketchProposalBatch(StrictBaseModel):
    rationale: str = ""
    subgoals: list[SketchSubgoal] = Field(min_length=1, max_length=24)
    final_subgoal_id: str = Field(min_length=1)


class SketchGenerator(Protocol):
    def generate(self, problem: str) -> ProofSketch: ...

    def revise(
        self,
        sketch: ProofSketch,
        *,
        failed_subgoal_id: str,
        reason: str,
    ) -> ProofSketch | None: ...


class RuleBasedSketchGenerator:
    """Sound hierarchical decomposition for polynomial divisibility claims."""

    def generate(self, problem: str) -> ProofSketch:
        parsed = ClaimParser().parse(problem)
        if parsed.kind != ClaimKind.DIVISIBILITY or parsed.expression is None or parsed.modulus is None:
            return ProofSketch(
                id=_sketch_id(problem, 0),
                problem=problem,
                subgoals=[SketchSubgoal(id="goal", statement=problem)],
                final_subgoal_id="goal",
                rationale="No domain decomposition is available; use one verified subgoal.",
            )
        variable = parsed.variables[0]
        modulus = abs(parsed.modulus)
        prime_powers = [int(p**e) for p, e in sorted(sp.factorint(modulus).items())]
        if len(prime_powers) <= 1:
            return ProofSketch(
                id=_sketch_id(problem, 0),
                problem=problem,
                subgoals=[SketchSubgoal(id="goal", statement=problem)],
                final_subgoal_id="goal",
                rationale="The modulus is a prime power, so no coprime decomposition is needed.",
                metadata={"domain": "divisibility"},
            )

        subgoals: list[SketchSubgoal] = []
        dependency_ids: list[str] = []
        for prime_power in prime_powers:
            subgoal_id = f"divisor-{prime_power}"
            dependency_ids.append(subgoal_id)
            subgoals.append(
                SketchSubgoal(
                    id=subgoal_id,
                    statement=(
                        f"{parsed.expression} is divisible by {prime_power} "
                        f"for every integer {variable}"
                    ),
                    kind="claim",
                    invented=True,
                    rationale=(
                        f"Prime-power bridge lemma for the target modulus {modulus}."
                    ),
                    metadata={
                        "edge_type": "lemma_invention",
                        "expression": parsed.expression,
                        "variable": variable,
                        "modulus": prime_power,
                        "necessary_for_target": True,
                        "target_modulus": modulus,
                    },
                )
            )
        subgoals.append(
            SketchSubgoal(
                id="compose-target",
                statement=problem,
                dependencies=dependency_ids,
                kind="compose_divisibility",
                rationale="Combine independently verified prime-power certificates by LCM.",
                metadata={
                    "expression": parsed.expression,
                    "variable": variable,
                    "target_modulus": modulus,
                },
            )
        )
        return ProofSketch(
            id=_sketch_id(problem, 0),
            problem=problem,
            subgoals=subgoals,
            final_subgoal_id="compose-target",
            rationale="Decompose the modulus into coprime prime powers, then compose certificates.",
            metadata={"domain": "divisibility", "prime_power_moduli": prime_powers},
        )

    def revise(
        self,
        sketch: ProofSketch,
        *,
        failed_subgoal_id: str,
        reason: str,
    ) -> ProofSketch | None:
        # Deterministic decomposition has no alternate sound plan. Returning None is an
        # explicit exhausted revision path rather than silently recursing forever.
        return None


class LLMSketchGenerator:
    """Structured high-level planner; every subgoal still requires deterministic proof."""

    def __init__(self, provider: LLMProvider, *, fallback: SketchGenerator | None = None) -> None:
        self.provider = provider
        self.fallback = fallback or RuleBasedSketchGenerator()
        self.last_error: str | None = None

    def generate(self, problem: str) -> ProofSketch:
        prompt = (
            "Create a high-level proof sketch as a DAG of independently verifiable subgoals. "
            "Do not claim any subgoal is proved. Use short stable ids and explicit dependencies.\n\n"
            f"Problem:\n{problem}\n"
        )
        try:
            batch = run_sync(self.provider.complete_json(prompt, SketchProposalBatch))
            return ProofSketch(
                id=_sketch_id(problem, 0),
                problem=problem,
                subgoals=batch.subgoals,
                final_subgoal_id=batch.final_subgoal_id,
                rationale=batch.rationale,
                metadata={"source": "llm_unverified_plan"},
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self.fallback.generate(problem)

    def revise(
        self,
        sketch: ProofSketch,
        *,
        failed_subgoal_id: str,
        reason: str,
    ) -> ProofSketch | None:
        prompt = (
            "Revise the proof-sketch DAG after a deterministic subgoal failure. Do not mark "
            "anything proved. Preserve only subgoals that remain logically useful.\n\n"
            f"Problem: {sketch.problem}\n"
            f"Failed subgoal: {failed_subgoal_id}\nReason: {reason}\n"
            f"Previous sketch JSON: {sketch.model_dump_json()}\n"
        )
        try:
            batch = run_sync(self.provider.complete_json(prompt, SketchProposalBatch))
            return ProofSketch(
                id=_sketch_id(sketch.problem, sketch.revision + 1),
                problem=sketch.problem,
                subgoals=batch.subgoals,
                final_subgoal_id=batch.final_subgoal_id,
                revision=sketch.revision + 1,
                rationale=batch.rationale,
                metadata={"source": "llm_unverified_revision"},
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None


@dataclass(slots=True)
class SubgoalResult:
    subgoal: SketchSubgoal
    outcome: SearchOutcome
    search_result: SearchResult | None
    certificate: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    dual_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def proved(self) -> bool:
        return self.outcome == SearchOutcome.PROVED


@dataclass(slots=True)
class HierarchicalSearchResult:
    outcome: SearchOutcome
    sketch: ProofSketch
    subgoal_results: list[SubgoalResult]
    revisions: int
    elapsed_ms: float
    invented_lemmas: list[LemmaVerification] = field(default_factory=list)
    reason: str = ""

    @property
    def final_certificate(self) -> dict[str, Any]:
        for result in reversed(self.subgoal_results):
            if result.subgoal.id == self.sketch.final_subgoal_id and result.certificate:
                return result.certificate
        if self.outcome == SearchOutcome.REFUTED:
            for result in reversed(self.subgoal_results):
                if result.outcome == SearchOutcome.REFUTED and result.certificate:
                    return result.certificate
        return {}


class DefaultSubgoalEnvironmentResolver:
    def __init__(
        self,
        *,
        max_modulus: int = 128,
        environment_decorator: Callable[[ProofSearchEnvironment, str], ProofSearchEnvironment] | None = None,
    ) -> None:
        self.max_modulus = max_modulus
        self.environment_decorator = environment_decorator

    def __call__(self, statement: str) -> ProofSearchEnvironment | None:
        parsed = ClaimParser().parse(statement)
        environment: ProofSearchEnvironment | None = None
        if parsed.kind == ClaimKind.DIVISIBILITY:
            try:
                environment = DivisibilityProofEnvironment(parsed, max_modulus=self.max_modulus)
            except ValueError:
                return None
        elif parsed.kind == ClaimKind.POLYNOMIAL_EQUATION:
            try:
                environment = PolynomialIdentityEnvironment(parsed)
            except ValueError:
                return None
        if environment is None:
            return None
        if self.environment_decorator is not None:
            environment = self.environment_decorator(environment, statement)
        return environment

    def build(
        self,
        subgoal: SketchSubgoal,
        dependency_results: dict[str, SubgoalResult],
    ) -> ProofSearchEnvironment | None:
        if subgoal.kind != "compose_divisibility":
            return self(subgoal.statement)
        dependencies = [
            CompositionDependency(
                subgoal_id=dependency_id,
                certificate=dependency_results[dependency_id].certificate,
            )
            for dependency_id in subgoal.dependencies
            if dependency_id in dependency_results and dependency_results[dependency_id].proved
        ]
        environment: ProofSearchEnvironment = DivisibilityCompositionEnvironment(
            expression=str(subgoal.metadata["expression"]),
            variable=str(subgoal.metadata["variable"]),
            target_modulus=int(subgoal.metadata["target_modulus"]),
            dependencies=dependencies,
        )
        if self.environment_decorator is not None:
            environment = self.environment_decorator(environment, subgoal.statement)
        return environment

    def build_refutation(self, subgoal: SketchSubgoal) -> ProofSearchEnvironment | None:
        parsed = ClaimParser().parse(subgoal.statement)
        if parsed.kind != ClaimKind.DIVISIBILITY:
            return None
        try:
            return DivisibilityRefutationEnvironment(parsed, max_modulus=self.max_modulus)
        except ValueError:
            return None


class HierarchicalProofSearch:
    """Sketch-level DAG whose required subgoals are solved by bounded proof DAGs."""

    def __init__(
        self,
        *,
        sketch_generator: SketchGenerator | None = None,
        resolver: DefaultSubgoalEnvironmentResolver | None = None,
        search_limits: SearchLimits | None = None,
        max_revisions: int = 1,
        dual_search: bool = False,
        lemma_generator: AbductiveLemmaGenerator | None = None,
    ) -> None:
        self.sketch_generator = sketch_generator or RuleBasedSketchGenerator()
        self.resolver = resolver or DefaultSubgoalEnvironmentResolver()
        self.search_limits = search_limits or SearchLimits()
        self.max_revisions = max(0, max_revisions)
        self.dual_search = dual_search
        self.lemma_generator = lemma_generator
        self._preverified_by_key: dict[str, LemmaVerification] = {}

    def solve(self, problem: str) -> HierarchicalSearchResult:
        started = time.perf_counter()
        sketch = self.sketch_generator.generate(problem)
        invented: list[LemmaVerification] = []
        if self.lemma_generator is not None:
            invented = self.lemma_generator.propose_and_verify(problem, problem)
            self._preverified_by_key = {
                item.candidate.key: item for item in invented if item.admitted
            }
            sketch = self._enrich_with_verified_lemmas(sketch, invented)
        else:
            self._preverified_by_key = {}

        revisions = 0
        last_results: list[SubgoalResult] = []
        while True:
            results: dict[str, SubgoalResult] = {}
            failed_required: SubgoalResult | None = None
            for subgoal in topological_subgoals(sketch):
                blocked = [dep for dep in subgoal.dependencies if dep not in results or not results[dep].proved]
                if blocked:
                    result = SubgoalResult(
                        subgoal=subgoal,
                        outcome=SearchOutcome.DEAD_END,
                        search_result=None,
                        reason=f"Required dependencies are unresolved: {blocked}",
                    )
                else:
                    result = self._solve_subgoal(subgoal, results)
                results[subgoal.id] = result
                if subgoal.required and not result.proved:
                    failed_required = result
                    break
            last_results = list(results.values())
            final = results.get(sketch.final_subgoal_id)
            if final is not None and final.proved:
                return HierarchicalSearchResult(
                    outcome=SearchOutcome.PROVED,
                    sketch=sketch,
                    subgoal_results=last_results,
                    revisions=revisions,
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
                    invented_lemmas=invented,
                    reason="All required sketch subgoals were independently verified and composed.",
                )
            if failed_required is None:
                reason = "The final sketch subgoal was not resolved."
                break
            if (
                failed_required.outcome == SearchOutcome.REFUTED
                and (
                    failed_required.subgoal.id == sketch.final_subgoal_id
                    or bool(failed_required.subgoal.metadata.get("necessary_for_target", False))
                )
            ):
                return HierarchicalSearchResult(
                    outcome=SearchOutcome.REFUTED,
                    sketch=sketch,
                    subgoal_results=last_results,
                    revisions=revisions,
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
                    invented_lemmas=invented,
                    reason=(
                        "A validated counterexample refuted a target-necessary subgoal."
                    ),
                )
            if revisions >= self.max_revisions:
                reason = f"Required subgoal {failed_required.subgoal.id!r} failed: {failed_required.reason}"
                break
            revised = self.sketch_generator.revise(
                sketch,
                failed_subgoal_id=failed_required.subgoal.id,
                reason=failed_required.reason,
            )
            if revised is None or revised.model_dump() == sketch.model_dump():
                reason = f"No distinct sketch revision was available after {failed_required.subgoal.id!r}."
                break
            sketch = revised
            revisions += 1

        return HierarchicalSearchResult(
            outcome=SearchOutcome.BUDGET_EXHAUSTED,
            sketch=sketch,
            subgoal_results=last_results,
            revisions=revisions,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            invented_lemmas=invented,
            reason=reason,
        )

    def _solve_subgoal(
        self,
        subgoal: SketchSubgoal,
        results: dict[str, SubgoalResult],
    ) -> SubgoalResult:
        lemma_key = str(subgoal.metadata.get("lemma_key", ""))
        preverified = self._preverified_by_key.get(lemma_key)
        if (
            bool(subgoal.metadata.get("preverified", False))
            and preverified is not None
            and preverified.admitted
        ):
            return SubgoalResult(
                subgoal=subgoal,
                outcome=SearchOutcome.PROVED,
                search_result=preverified.search_result,
                certificate=dict(preverified.certificate),
                reason=(
                    "Reused the independent deterministic verification performed during "
                    "abductive lemma admission."
                ),
            )
        environment = self.resolver.build(subgoal, results)
        if environment is None:
            return SubgoalResult(
                subgoal=subgoal,
                outcome=SearchOutcome.UNSUPPORTED,
                search_result=None,
                reason="No deterministic environment supports this subgoal.",
            )
        refutation = self.resolver.build_refutation(subgoal) if self.dual_search else None
        if refutation is not None:
            dual = DualProofSearch(
                environment,
                refutation,
                search_limits=self.search_limits,
                dual_limits=DualSearchLimits(
                    max_total_iterations=max(2, self.search_limits.max_iterations * 2),
                    timeout_seconds=max(1.0, self.search_limits.timeout_seconds * 2),
                ),
            ).search()
            proof_result = dual.proof_result
            if dual.outcome == DualOutcome.REFUTED:
                ref_path = dual.refutation_result.best_path
                certificate = ref_path[-1].certificate if ref_path else {}
                return SubgoalResult(
                    subgoal=subgoal,
                    outcome=SearchOutcome.REFUTED,
                    search_result=dual.refutation_result,
                    certificate=dict(certificate),
                    reason=dual.reason,
                    dual_metadata={
                        "total_iterations": dual.total_iterations,
                        "proof_iterations": dual.proof_result.iterations,
                        "proof_node_count": len(dual.proof_result.dag.nodes),
                        "proof_edge_count": len(dual.proof_result.dag.edges),
                        "refutation_iterations": dual.refutation_result.iterations,
                        "refutation_node_count": len(dual.refutation_result.dag.nodes),
                        "refutation_edge_count": len(dual.refutation_result.dag.edges),
                        "exchange_events": dual.exchange_events,
                        "killed_proof_nodes": dual.killed_proof_nodes,
                    },
                )
            search = proof_result
            certificate = search.best_path[-1].certificate if search.best_path else {}
            resolved_outcome = (
                SearchOutcome.PROVED
                if dual.outcome == DualOutcome.PROVED
                else SearchOutcome.ERROR
                if dual.outcome == DualOutcome.ERROR
                else SearchOutcome.TIMEOUT
                if dual.outcome == DualOutcome.TIMEOUT
                else search.outcome
            )
            return SubgoalResult(
                subgoal=subgoal,
                outcome=resolved_outcome,
                search_result=search,
                certificate=dict(certificate),
                reason=dual.reason,
                dual_metadata={
                    "total_iterations": dual.total_iterations,
                    "proof_iterations": dual.proof_result.iterations,
                    "proof_node_count": len(dual.proof_result.dag.nodes),
                    "proof_edge_count": len(dual.proof_result.dag.edges),
                    "refutation_iterations": dual.refutation_result.iterations,
                    "refutation_node_count": len(dual.refutation_result.dag.nodes),
                    "refutation_edge_count": len(dual.refutation_result.dag.edges),
                    "exchange_events": dual.exchange_events,
                    "killed_proof_nodes": dual.killed_proof_nodes,
                },
            )
        search = ProofMCTS(environment, self.search_limits).search()
        certificate = search.best_path[-1].certificate if search.best_path else {}
        return SubgoalResult(
            subgoal=subgoal,
            outcome=search.outcome,
            search_result=search,
            certificate=dict(certificate),
            reason=search.reason,
        )

    @staticmethod
    def _enrich_with_verified_lemmas(
        sketch: ProofSketch,
        verifications: list[LemmaVerification],
    ) -> ProofSketch:
        existing_statements = {" ".join(item.statement.casefold().split()) for item in sketch.subgoals}
        subgoals = list(sketch.subgoals)
        for index, verification in enumerate(verifications):
            if not verification.admitted:
                continue
            normalized = " ".join(verification.candidate.statement.casefold().split())
            if normalized in existing_statements:
                continue
            subgoals.append(
                SketchSubgoal(
                    id=f"invented-{index}",
                    statement=verification.candidate.statement,
                    required=False,
                    invented=True,
                    rationale=verification.candidate.rationale,
                    metadata={
                        "lemma_key": verification.candidate.key,
                        "source": verification.candidate.source,
                        "preverified": True,
                    },
                )
            )
            existing_statements.add(normalized)
        return ProofSketch(
            **{
                **sketch.model_dump(),
                "subgoals": subgoals,
                "metadata": {
                    **sketch.metadata,
                    "independently_verified_invented_lemmas": sum(
                        1 for item in verifications if item.admitted
                    ),
                },
            }
        )


def topological_subgoals(sketch: ProofSketch) -> list[SketchSubgoal]:
    by_id = {item.id: item for item in sketch.subgoals}
    indegree = {item.id: len(item.dependencies) for item in sketch.subgoals}
    dependents: dict[str, list[str]] = {item.id: [] for item in sketch.subgoals}
    for item in sketch.subgoals:
        for dependency in item.dependencies:
            if dependency not in by_id:
                raise ValueError(f"Unknown dependency {dependency!r}.")
            dependents[dependency].append(item.id)
    queue = [item.id for item in sketch.subgoals if indegree[item.id] == 0]
    ordered: list[SketchSubgoal] = []
    while queue:
        current = queue.pop(0)
        ordered.append(by_id[current])
        for dependent in dependents[current]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                queue.append(dependent)
    if len(ordered) != len(sketch.subgoals):
        raise ValueError("Proof sketch contains a dependency cycle.")
    return ordered


def _sketch_id(problem: str, revision: int) -> str:
    digest = hashlib.sha256(f"{problem}\0{revision}".encode("utf-8")).hexdigest()[:16]
    return f"SK-{digest}"
