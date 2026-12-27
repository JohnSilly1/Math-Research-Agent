from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class LLMUsageSnapshot:
    """Cumulative provider usage without response content or credentials."""

    api_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_prompt_tokens: int = 0
    total_tokens: int = 0

    def delta(self, earlier: LLMUsageSnapshot) -> LLMUsageSnapshot:
        return LLMUsageSnapshot(
            api_requests=max(0, self.api_requests - earlier.api_requests),
            prompt_tokens=max(0, self.prompt_tokens - earlier.prompt_tokens),
            completion_tokens=max(0, self.completion_tokens - earlier.completion_tokens),
            reasoning_tokens=max(0, self.reasoning_tokens - earlier.reasoning_tokens),
            cached_prompt_tokens=max(
                0,
                self.cached_prompt_tokens - earlier.cached_prompt_tokens,
            ),
            total_tokens=max(0, self.total_tokens - earlier.total_tokens),
        )


@runtime_checkable
class UsageReportingLLMProvider(Protocol):
    def usage_snapshot(self) -> LLMUsageSnapshot:
        """Return cumulative usage counters."""
