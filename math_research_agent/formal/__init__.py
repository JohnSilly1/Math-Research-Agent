"""Formal proof generation, real Lean checking, and tactic-state search."""

from math_research_agent.formal.cache import CachingLeanTacticDriver, SQLiteLeanTacticCache
from math_research_agent.formal.checker import LeanCLIProofChecker, LeanProofChecker
from math_research_agent.formal.tactic_search import (
    LeanBatchProofSearchService,
    LeanCLITacticDriver,
    LeanProofSearchEnvironment,
    StaticLeanTacticGenerator,
)

__all__ = [
    "CachingLeanTacticDriver",
    "LeanBatchProofSearchService",
    "LeanCLITacticDriver",
    "LeanCLIProofChecker",
    "LeanProofChecker",
    "LeanProofSearchEnvironment",
    "SQLiteLeanTacticCache",
    "StaticLeanTacticGenerator",
]
