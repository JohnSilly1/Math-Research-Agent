from __future__ import annotations

from typing import Protocol

from math_research_agent.core.schemas import (
    FailurePattern,
    FailurePatternMatch,
    StrategyMemoryMatch,
    StrategyMemoryRecord,
)
from math_research_agent.memory.schemas import FailurePatternQuery, StrategyMemoryQuery


class StrategyMemory(Protocol):
    def remember(self, record: StrategyMemoryRecord) -> str:
        """Persist a validated strategy record and return its id."""

    def remember_many(self, records: list[StrategyMemoryRecord]) -> list[str]:
        """Persist validated records in one transaction when supported."""

    def search(self, query: StrategyMemoryQuery) -> list[StrategyMemoryMatch]:
        """Run hybrid structured + vector retrieval."""

    def count(self) -> int:
        """Return the number of persisted records."""

    def close(self) -> None:
        """Release persistence resources."""


class NegativeKnowledgeMemory(Protocol):
    def remember_failure(self, pattern: FailurePattern) -> str:
        """Persist one validated failure pattern and return its id."""

    def remember_failures(self, patterns: list[FailurePattern]) -> list[str]:
        """Persist validated failure patterns in one transaction when supported."""

    def search_failures(self, query: FailurePatternQuery) -> list[FailurePatternMatch]:
        """Run hybrid structured + vector retrieval over anti-patterns."""

    def count_failures(self) -> int:
        """Return the number of persisted failure patterns."""

    def close(self) -> None:
        """Release persistence resources."""
