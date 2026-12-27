from __future__ import annotations

from collections.abc import Iterable

from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    HypothesisStatus,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.formal.tool import FormalProofTool
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.math_tools.tool_registry import (
    ToolContext,
    ToolRegistry,
    build_default_tool_registry,
)
from math_research_agent.research.candidate_identity import semantic_evidence_key
from math_research_agent.research.claim_parser import (
    ClaimKind,
    ParsedClaim,
    parsed_claim_from_metadata,
)
from math_research_agent.research.tool_routing import route_tools_for_hypothesis
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata


class ExperimentRunner:
    def __init__(
        self,
        config: AgentConfig,
        *,
        registry: ToolRegistry | None = None,
        formal_tool: FormalProofTool | None = None,
    ) -> None:
        self.config = config
        self.registry = registry or build_default_tool_registry(config, formal_tool=formal_tool)

    def run(
        self,
        state: TaskState,
        hypotheses: Iterable[Hypothesis] | None = None,
        *,
        max_results: int | None = None,
    ) -> list[ExperimentResult]:
        results: list[ExperimentResult] = []
        selected = list(hypotheses) if hypotheses is not None else state.hypotheses
        for hypothesis in selected:
            if max_results is not None and len(results) >= max_results:
                break
            hypothesis.status = HypothesisStatus.TESTING
            state.add_event("hypothesis_testing_started", {"hypothesis_id": hypothesis.id})

            remaining = None if max_results is None else max_results - len(results)
            tool_results = self._run_requested_tools(
                state, hypothesis, max_results=remaining
            )

            for result, duration_ms in tool_results:
                state.add_experiment_result(result)
                self._log_execution_event(state, result, duration_ms)
                results.append(result)

        return results

    def run_requests(
        self,
        state: TaskState,
        hypothesis: Hypothesis,
        request_names: list[str],
        *,
        max_results: int | None = None,
    ) -> list[ExperimentResult]:
        """Run explicit typed requests while preserving structured logging."""
        if max_results is not None:
            request_names = request_names[:max_results]
        hypothesis.status = HypothesisStatus.TESTING
        state.add_event(
            "hypothesis_testing_started",
            {"hypothesis_id": hypothesis.id, "request_names": request_names},
        )
        results: list[ExperimentResult] = []
        for result, duration_ms in self._run_requested_tools(
            state,
            hypothesis,
            request_names=request_names,
            max_results=max_results,
        ):
            state.add_experiment_result(result)
            self._log_execution_event(state, result, duration_ms)
            results.append(result)
        return results

    def _run_requested_tools(
        self,
        state: TaskState,
        hypothesis: Hypothesis,
        *,
        request_names: list[str] | None = None,
        max_results: int | None = None,
    ) -> list[tuple[ExperimentResult, float]]:
        selected_requests = (
            list(request_names)
            if request_names is not None
            else list(hypothesis.tests_to_run)
        )
        contract = hypothesis.metadata.get("research_contract")
        requires_candidate = bool(
            isinstance(contract, dict)
            and contract.get("requires_concrete_answer") is True
        )
        if requires_candidate:
            typed_candidate = typed_candidate_from_metadata(
                hypothesis.metadata,
                candidate_answer=hypothesis.candidate_answer,
                candidate_kind=hypothesis.candidate_kind,
                fallback_claim=hypothesis.claim,
            )
            if typed_candidate is None:
                hypothesis.metadata["candidate_executable"] = False
                hypothesis.metadata["typed_candidate_integrity_error"] = True
                return [(
                    ExperimentResult(
                        id=f"E-{hypothesis.id}-candidate-integrity-failed",
                        hypothesis_id=hypothesis.id,
                        tool_name="candidate_validation",
                        status=ExperimentStatus.FAILED,
                        verification_level=VerificationLevel.UNCHECKED,
                        input_data={"candidate_answer": hypothesis.candidate_answer},
                        output_data={
                            "candidate_invalid": True,
                            "reason": "The admitted typed candidate is missing or failed its source-digest integrity check.",
                        },
                        notes=(
                            "Execution was blocked before tool routing because the typed candidate "
                            "did not match the fields admitted at the trust boundary."
                        ),
                    ),
                    0.0,
                )]
        if (
            not selected_requests
            and isinstance(contract, dict)
            and contract.get("requires_concrete_answer") is True
            and hypothesis.metadata.get("candidate_executable") is True
        ):
            selected_requests = ["candidate_falsification", "candidate_symbolic_check"]
        if not selected_requests:
            return [(
                ExperimentResult(
                    id=f"E-{hypothesis.id}-no-tools",
                    hypothesis_id=hypothesis.id,
                    tool_name="experiment_runner",
                    status=ExperimentStatus.SKIPPED,
                    verification_level=VerificationLevel.UNCHECKED,
                    input_data={"claim": hypothesis.claim},
                    notes="No tests were selected for this hypothesis.",
                ),
                0.0,
            )]

        parsed_claim = parsed_claim_from_metadata(hypothesis.metadata)
        selected_requests = _build_safe_tool_plan(
            selected_requests,
            parsed_claim=parsed_claim,
            registered=set(self.registry.registered_requests()),
        )
        tool_route = route_tools_for_hypothesis(
            hypothesis,
            selected_requests,
            parsed_claim=parsed_claim,
        )
        selected_requests = list(tool_route.selected)
        hypothesis.metadata["runtime_tool_route"] = {
            "reason": tool_route.reason,
            "requested": list(tool_route.requested),
            "selected": list(tool_route.selected),
            "rejected_incompatible": list(tool_route.rejected_incompatible),
        }
        context = ToolContext(
            hypothesis=hypothesis,
            parsed_claim=parsed_claim,
            config=self.config,
        )
        if max_results is not None:
            selected_requests = selected_requests[:max_results]
        executed: list[tuple[ExperimentResult, float]] = []
        for request_name in selected_requests:
            cache_key = semantic_evidence_key(state.problem_spec, hypothesis, request_name)
            cached = (
                self._cached_result(state, cache_key)
                if request_name in _CACHEABLE_REQUESTS
                else None
            )
            if cached is not None:
                result = self._reuse_result(
                    cached,
                    hypothesis=hypothesis,
                    request_name=request_name,
                    cache_key=cache_key,
                )
                executed.append((result, 0.0))
                if is_any_trusted_counterexample(parsed_claim, result):
                    break
                continue

            result, duration_ms = self.registry.execute(request_name, context)
            result.input_data.setdefault("request_name", request_name)
            result.output_data.setdefault("_semantic_evidence_key", cache_key)
            result.output_data.setdefault("_evidence_reused", False)
            executed.append((result, duration_ms))
            # A schema-validated candidate counterexample is terminal for this semantic
            # candidate. Running later symbolic/formal requests can only waste compute and can
            # accidentally overwrite the decisive negative evidence.
            if is_any_trusted_counterexample(parsed_claim, result):
                break
        return executed

    @staticmethod
    def _cached_result(state: TaskState, cache_key: str) -> ExperimentResult | None:
        for result in reversed(state.experiment_results):
            if result.output_data.get("_semantic_evidence_key") != cache_key:
                continue
            if result.output_data.get("_evidence_reused") is True:
                continue
            if result.status not in {
                ExperimentStatus.PASSED,
                ExperimentStatus.SYMBOLIC_SUPPORT,
                ExperimentStatus.COUNTEREXAMPLE_FOUND,
                ExperimentStatus.FORMAL_ACCEPTED,
            }:
                continue
            return result
        return None

    @staticmethod
    def _reuse_result(
        source: ExperimentResult,
        *,
        hypothesis: Hypothesis,
        request_name: str,
        cache_key: str,
    ) -> ExperimentResult:
        output_data = dict(source.output_data)
        output_data.update(
            {
                "_semantic_evidence_key": cache_key,
                "_evidence_reused": True,
                "_evidence_origin_experiment_id": source.id,
            }
        )
        input_data = dict(source.input_data)
        input_data["request_name"] = request_name
        return source.model_copy(
            update={
                "id": f"E-{hypothesis.id}-{request_name}-reuse-{len(hypothesis.experiments) + 1}",
                "hypothesis_id": hypothesis.id,
                "input_data": input_data,
                "output_data": output_data,
                "notes": (
                    f"Reused deterministic evidence from {source.id}; no tool execution or "
                    f"compute charge was incurred. {source.notes}"
                ).strip(),
            },
            deep=True,
        )

    @staticmethod
    def _log_execution_event(
        state: TaskState,
        result: ExperimentResult,
        duration_ms: float,
    ) -> None:
        reused = result.output_data.get("_evidence_reused") is True
        state.add_event(
            "evidence_cache_hit" if reused else "tool_call_logged",
            {
                "tool_name": result.tool_name,
                "hypothesis_id": result.hypothesis_id,
                "input_data": result.input_data,
                "output_data": result.output_data,
                "status": result.status.value,
                "verification_level": int(result.verification_level),
                "error": result.error,
                "duration_ms": duration_ms,
            },
        )


_CACHEABLE_REQUESTS = {
    "candidate_falsification",
    "candidate_symbolic_check",
    "bounded_integer_testing",
    "counterexample_search",
    "symbolic_factorization",
    "algebra_solve",
    "inequality_rewrite",
}


_TOOL_ALIASES: dict[str, str] = {
    "candidate_check": "candidate_falsification",
    "falsify_candidate": "candidate_falsification",
    "verify_candidate": "candidate_symbolic_check",
    "symbolic_candidate_check": "candidate_symbolic_check",
    "brute_force": "bounded_integer_testing",
    "bounded_test": "bounded_integer_testing",
    "bounded_integer_divisibility": "bounded_integer_testing",
    "random_test": "bounded_integer_testing",
    "sample": "bounded_integer_testing",
    "sampling": "bounded_integer_testing",
    "find_counterexample": "counterexample_search",
    "counterexample": "counterexample_search",
    "factorization": "symbolic_factorization",
    "symbolic": "symbolic_factorization",
    "sympy_factor": "symbolic_factorization",
    "modular_arithmetic": "symbolic_factorization",
    "modular_check": "symbolic_factorization",
}


def _normalize_tool_request(raw: str, registered: set[str]) -> str | None:
    compact = "_".join(raw.strip().lower().replace("-", "_").split())
    if compact in registered:
        return compact
    alias = _TOOL_ALIASES.get(compact)
    if alias in registered:
        return alias
    return None


def _default_tool_plan(parsed_claim: ParsedClaim | None, registered: set[str]) -> list[str]:
    if parsed_claim is None:
        candidates = ["counterexample_search"]
    elif parsed_claim.kind == ClaimKind.DIVISIBILITY:
        candidates = [
            "counterexample_search",
            "bounded_integer_testing",
            "symbolic_factorization",
        ]
    elif parsed_claim.kind == ClaimKind.POLYNOMIAL_EQUATION:
        candidates = ["counterexample_search", "algebra_solve"]
    elif parsed_claim.kind == ClaimKind.INEQUALITY:
        candidates = ["counterexample_search", "inequality_rewrite"]
    elif parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
        candidates = ["counterexample_search"]
    else:
        candidates = ["counterexample_search"]
    return [candidate for candidate in candidates if candidate in registered]


def _build_safe_tool_plan(
    requested: list[str],
    *,
    parsed_claim: ParsedClaim | None,
    registered: set[str],
) -> list[str]:
    """Map only known aliases and guarantee a deterministic plan for typed claims.

    Human-readable LLM prose is never executed as a tool identifier. Unknown names
    are discarded; supported claim kinds receive a deterministic fallback suite.
    """
    normalized: list[str] = []
    for raw in requested:
        tool = _normalize_tool_request(raw, registered)
        if tool is not None and tool not in normalized:
            normalized.append(tool)

    if normalized:
        return normalized

    defaults = _default_tool_plan(parsed_claim, registered)
    if defaults:
        return defaults

    # Preserve structured SKIPPED behavior for unknown claims or custom registries.
    return list(requested)
