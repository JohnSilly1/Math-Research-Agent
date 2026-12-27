from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    VerificationLevel,
)
from math_research_agent.formal.tool import FormalProofTool
from math_research_agent.math_tools.brute_force_tool import bounded_integer_divisibility_check
from math_research_agent.math_tools.counterexample_tool import find_counterexample
from math_research_agent.math_tools.safe_execution import run_tool_safely
from math_research_agent.math_tools.synthesis_tool import (
    falsify_answer_candidate,
    symbolically_check_answer_candidate,
)
from math_research_agent.math_tools.sympy_tool import (
    factor_known_integer_expression,
    rewrite_basic_square_inequality,
    solve_univariate_polynomial_equation,
)
from math_research_agent.research.claim_parser import ParsedClaim


@dataclass(frozen=True, slots=True)
class ToolContext:
    hypothesis: Hypothesis
    parsed_claim: ParsedClaim | None
    config: AgentConfig


class ToolHandler(Protocol):
    request_name: str
    tool_name: str

    def invoke(self, context: ToolContext) -> ExperimentResult:
        """Execute one typed tool request and return a structured result."""

    def timeout_seconds(self, config: AgentConfig) -> float:
        """Return the timeout used by run_tool_safely."""


@dataclass(frozen=True, slots=True)
class CallableToolHandler:
    request_name: str
    tool_name: str
    callback: Callable[[ToolContext], ExperimentResult]
    timeout_selector: Callable[[AgentConfig], float] = lambda config: config.tool_timeout_seconds

    def invoke(self, context: ToolContext) -> ExperimentResult:
        return self.callback(context)

    def timeout_seconds(self, config: AgentConfig) -> float:
        return self.timeout_selector(config)


class FormalToolHandler:
    request_name = "formal_proof"
    tool_name = "lean4_formal_prover"

    def __init__(self, tool: FormalProofTool) -> None:
        self.tool = tool

    def invoke(self, context: ToolContext) -> ExperimentResult:
        return self.tool.run(
            context.parsed_claim,
            hypothesis_id=context.hypothesis.id,
            timeout_seconds=context.config.formal_tool_timeout_seconds,
        )

    def timeout_seconds(self, config: AgentConfig) -> float:
        return config.formal_tool_timeout_seconds


class ToolRegistry:
    def __init__(self, handlers: list[ToolHandler] | None = None) -> None:
        self._handlers: dict[str, ToolHandler] = {}
        for handler in handlers or []:
            self.register(handler)

    def register(self, handler: ToolHandler, *, replace: bool = False) -> None:
        if handler.request_name in self._handlers and not replace:
            raise ValueError(f"Tool request {handler.request_name!r} is already registered.")
        self._handlers[handler.request_name] = handler

    def registered_requests(self) -> tuple[str, ...]:
        return tuple(sorted(self._handlers))

    def execute(
        self,
        request_name: str,
        context: ToolContext,
    ) -> tuple[ExperimentResult, float]:
        handler = self._handlers.get(request_name)
        if handler is None:
            return (
                ExperimentResult(
                    id=f"E-{context.hypothesis.id}-{request_name}",
                    hypothesis_id=context.hypothesis.id,
                    tool_name=request_name,
                    status=ExperimentStatus.SKIPPED,
                    verification_level=VerificationLevel.UNCHECKED,
                    input_data={"claim": context.hypothesis.claim},
                    notes=f"No runner is registered for test {request_name!r}.",
                ),
                0.0,
            )
        return run_tool_safely(
            handler.tool_name,
            context.hypothesis.id,
            context.hypothesis.claim,
            handler.timeout_seconds(context.config),
            lambda: handler.invoke(context),
        )


def build_default_tool_registry(
    config: AgentConfig,
    *,
    formal_tool: FormalProofTool | None = None,
) -> ToolRegistry:
    handlers: list[ToolHandler] = [
        CallableToolHandler(
            request_name="candidate_falsification",
            tool_name="candidate_falsification",
            callback=lambda ctx: falsify_answer_candidate(ctx.hypothesis),
        ),
        CallableToolHandler(
            request_name="candidate_symbolic_check",
            tool_name="candidate_symbolic_check",
            callback=lambda ctx: symbolically_check_answer_candidate(ctx.hypothesis),
        ),
        CallableToolHandler(
            request_name="bounded_integer_testing",
            tool_name="bounded_integer_divisibility",
            callback=lambda ctx: bounded_integer_divisibility_check(
                ctx.hypothesis.claim,
                ctx.hypothesis.id,
                ctx.config.brute_force_min,
                ctx.config.brute_force_max,
                ctx.parsed_claim,
            ),
        ),
        CallableToolHandler(
            request_name="counterexample_search",
            tool_name="counterexample_search",
            callback=lambda ctx: find_counterexample(
                ctx.hypothesis.claim,
                ctx.hypothesis.id,
                ctx.config.brute_force_min,
                ctx.config.brute_force_max,
                ctx.parsed_claim,
            ),
        ),
        CallableToolHandler(
            request_name="symbolic_factorization",
            tool_name="sympy_factor",
            callback=lambda ctx: factor_known_integer_expression(
                ctx.hypothesis.claim,
                ctx.hypothesis.id,
                ctx.parsed_claim,
                ctx.config.max_symbolic_modulus,
            ),
        ),
        CallableToolHandler(
            request_name="algebra_solve",
            tool_name="algebra_solve",
            callback=lambda ctx: solve_univariate_polynomial_equation(
                ctx.hypothesis.claim,
                ctx.hypothesis.id,
                ctx.parsed_claim,
            ),
        ),
        CallableToolHandler(
            request_name="inequality_rewrite",
            tool_name="inequality_rewrite",
            callback=lambda ctx: rewrite_basic_square_inequality(
                ctx.hypothesis.claim,
                ctx.hypothesis.id,
                ctx.parsed_claim,
            ),
        ),
    ]
    registry = ToolRegistry(handlers)
    if config.formal_enabled and formal_tool is not None:
        registry.register(FormalToolHandler(formal_tool))
    return registry
