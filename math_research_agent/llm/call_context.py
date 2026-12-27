from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

_LLM_CALL_CONTEXT: ContextVar[str | None] = ContextVar(
    "math_research_agent_llm_call_context",
    default=None,
)


def current_llm_call_context() -> str | None:
    """Return the logical caller id propagated through async/thread provider boundaries."""

    return _LLM_CALL_CONTEXT.get()


@contextmanager
def bind_llm_call_context(context_id: str) -> Iterator[None]:
    """Bind one logical LLM caller without relying on operating-system thread identity.

    ``asyncio.to_thread`` copies ``contextvars`` into its worker, so provider telemetry keeps the
    swarm-agent provenance even though the synchronous SDK runs in a different thread.
    """

    token: Token[str | None] = _LLM_CALL_CONTEXT.set(context_id)
    try:
        yield
    finally:
        _LLM_CALL_CONTEXT.reset(token)
