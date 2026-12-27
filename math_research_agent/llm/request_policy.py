from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass

_ALLOWED_REASONING_EFFORTS = {"low", "medium", "high", "max"}


@dataclass(frozen=True, slots=True)
class LLMRequestPolicy:
    """Stage-local generation policy propagated across async/thread boundaries.

    ``None`` means inherit the provider default.  The policy can only lower or preserve the
    provider's token cap; it cannot silently raise the user-declared maximum.
    """

    label: str
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("request-policy label must be non-empty")
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in _ALLOWED_REASONING_EFFORTS
        ):
            raise ValueError("unsupported stage reasoning effort")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("stage max_tokens must be >= 1")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("stage timeout_seconds must be > 0")


_LLM_REQUEST_POLICY: ContextVar[LLMRequestPolicy | None] = ContextVar(
    "math_research_agent_llm_request_policy",
    default=None,
)


def current_llm_request_policy() -> LLMRequestPolicy | None:
    return _LLM_REQUEST_POLICY.get()


@contextmanager
def bind_llm_request_policy(policy: LLMRequestPolicy) -> Iterator[None]:
    token: Token[LLMRequestPolicy | None] = _LLM_REQUEST_POLICY.set(policy)
    try:
        yield
    finally:
        _LLM_REQUEST_POLICY.reset(token)


def resolve_request_policy(
    *,
    default_reasoning_effort: str | None,
    default_max_tokens: int,
    default_timeout_seconds: float | None = None,
) -> tuple[str | None, int, float | None, str | None]:
    policy = current_llm_request_policy()
    if policy is None:
        return (
            default_reasoning_effort,
            default_max_tokens,
            default_timeout_seconds,
            None,
        )
    reasoning_effort = (
        policy.reasoning_effort
        if policy.reasoning_effort is not None
        else default_reasoning_effort
    )
    max_tokens = (
        min(default_max_tokens, policy.max_tokens)
        if policy.max_tokens is not None
        else default_max_tokens
    )
    timeout_seconds = (
        min(default_timeout_seconds, policy.timeout_seconds)
        if default_timeout_seconds is not None and policy.timeout_seconds is not None
        else (
            policy.timeout_seconds
            if policy.timeout_seconds is not None
            else default_timeout_seconds
        )
    )
    return reasoning_effort, max_tokens, timeout_seconds, policy.label
