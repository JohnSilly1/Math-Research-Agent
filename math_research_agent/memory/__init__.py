"""Persistent, typed memory for successful strategies and failure patterns."""

from math_research_agent.memory.embedding import (
    BatchEmbeddingProvider,
    CallableEmbeddingProvider,
    EmbeddingProvider,
    MathNormalizedHashEmbedder,
    SentenceTransformerEmbedder,
    build_embedding_provider,
    embed_many,
)
from math_research_agent.memory.negative_service import (
    NegativeKnowledgeService,
    RuleBasedFailureGeneralizer,
)
from math_research_agent.memory.service import StrategyMemoryService
from math_research_agent.memory.sqlite_negative_store import SQLiteNegativeKnowledgeMemory
from math_research_agent.memory.sqlite_store import SQLiteStrategyMemory

__all__ = [
    "CallableEmbeddingProvider",
    "BatchEmbeddingProvider",
    "EmbeddingProvider",
    "build_embedding_provider",
    "embed_many",
    "MathNormalizedHashEmbedder",
    "NegativeKnowledgeService",
    "RuleBasedFailureGeneralizer",
    "SentenceTransformerEmbedder",
    "SQLiteNegativeKnowledgeMemory",
    "SQLiteStrategyMemory",
    "StrategyMemoryService",
]
