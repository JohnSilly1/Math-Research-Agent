from __future__ import annotations

import json
import os
import sqlite3
import struct
import threading
from pathlib import Path

from math_research_agent.core.schemas import StrategyMemoryMatch, StrategyMemoryRecord
from math_research_agent.memory.embedding import (
    EmbeddingProvider,
    MathNormalizedHashEmbedder,
    cosine_similarities_float32_blobs,
    embed_many,
)
from math_research_agent.memory.schemas import StrategyMemoryQuery


class SQLiteStrategyMemory:
    """
    Small production-oriented hybrid memory.

    Structured predicates are resolved by SQLite indexes/association tables before cosine
    ranking. Embeddings are fixed at insertion time, so ``remember`` never retrains or rebuilds
    the index. For very large corpora, the same ``StrategyMemory`` protocol can be implemented
    by an HNSW/FAISS adapter without changing the agent loop.
    """

    def __init__(
        self,
        path: str = ":memory:",
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.path = path
        self.embedder = embedder or MathNormalizedHashEmbedder()
        if path != ":memory:":
            Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS strategy_memory (
                    id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    verification_level INTEGER NOT NULL,
                    claim_verdict TEXT NOT NULL,
                    embedder_id TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    metadata_json TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_strategy_memory_domain
                    ON strategy_memory(domain);
                CREATE INDEX IF NOT EXISTS idx_strategy_memory_level
                    ON strategy_memory(verification_level);
                CREATE INDEX IF NOT EXISTS idx_strategy_memory_verdict
                    ON strategy_memory(claim_verdict);
                CREATE TABLE IF NOT EXISTS strategy_memory_tools (
                    memory_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    PRIMARY KEY (memory_id, tool),
                    FOREIGN KEY (memory_id) REFERENCES strategy_memory(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_strategy_memory_tools_tool
                    ON strategy_memory_tools(tool);
                CREATE TABLE IF NOT EXISTS strategy_memory_tags (
                    memory_id TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    PRIMARY KEY (memory_id, tag),
                    FOREIGN KEY (memory_id) REFERENCES strategy_memory(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_strategy_memory_tags_tag
                    ON strategy_memory_tags(tag);
                """
            )

    def remember(self, record: StrategyMemoryRecord) -> str:
        return self.remember_many([record])[0]

    def remember_many(self, records: list[StrategyMemoryRecord]) -> list[str]:
        if not records:
            return []
        vectors = embed_many(
            self.embedder,
            [self._embedding_text(record) for record in records],
        )
        with self._lock, self._connection:
            for record, vector in zip(records, vectors, strict=True):
                self._remember_unlocked(record, vector)
        return [record.id for record in records]

    def _remember_unlocked(
        self,
        record: StrategyMemoryRecord,
        vector: list[float],
    ) -> None:
        blob = struct.pack(f"<{len(vector)}f", *vector)
        record_json = json.dumps(
            record.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
        )
        metadata_json = json.dumps(record.metadata, ensure_ascii=False, sort_keys=True)
        self._connection.execute(
            """
            INSERT INTO strategy_memory(
                id, domain, verification_level, claim_verdict, embedder_id,
                embedding_dim, embedding, metadata_json, record_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                domain=excluded.domain,
                verification_level=excluded.verification_level,
                claim_verdict=excluded.claim_verdict,
                embedder_id=excluded.embedder_id,
                embedding_dim=excluded.embedding_dim,
                embedding=excluded.embedding,
                metadata_json=excluded.metadata_json,
                record_json=excluded.record_json,
                created_at=excluded.created_at
            """,
            (
                record.id,
                record.domain.value,
                int(record.verification_level),
                record.claim_verdict.value,
                self.embedder.model_id,
                self.embedder.dimensions,
                blob,
                metadata_json,
                record_json,
                record.created_at.isoformat(),
            ),
        )
        self._connection.execute(
            "DELETE FROM strategy_memory_tools WHERE memory_id = ?", (record.id,)
        )
        self._connection.execute(
            "DELETE FROM strategy_memory_tags WHERE memory_id = ?", (record.id,)
        )
        self._connection.executemany(
            "INSERT OR IGNORE INTO strategy_memory_tools(memory_id, tool) VALUES (?, ?)",
            [(record.id, tool) for tool in sorted(set(record.tools))],
        )
        self._connection.executemany(
            "INSERT OR IGNORE INTO strategy_memory_tags(memory_id, tag) VALUES (?, ?)",
            [(record.id, tag) for tag in sorted(set(record.tags))],
        )

    def search(self, query: StrategyMemoryQuery) -> list[StrategyMemoryMatch]:
        clauses = ["verification_level >= ?", "embedding_dim = ?", "embedder_id = ?"]
        params: list[object] = [
            int(query.min_verification_level),
            self.embedder.dimensions,
            self.embedder.model_id,
        ]
        if query.domain is not None:
            clauses.append("domain = ?")
            params.append(query.domain.value)
        if query.verdicts:
            placeholders = ",".join("?" for _ in query.verdicts)
            clauses.append(f"claim_verdict IN ({placeholders})")
            params.extend(verdict.value for verdict in query.verdicts)
        for tool in sorted(set(query.required_tools)):
            clauses.append(
                "EXISTS (SELECT 1 FROM strategy_memory_tools t "
                "WHERE t.memory_id = strategy_memory.id AND t.tool = ?)"
            )
            params.append(tool)
        for tag in sorted(set(query.required_tags)):
            clauses.append(
                "EXISTS (SELECT 1 FROM strategy_memory_tags g "
                "WHERE g.memory_id = strategy_memory.id AND g.tag = ?)"
            )
            params.append(tag)
        sql = (
            "SELECT record_json, metadata_json, embedding, embedding_dim, "
            "verification_level, created_at "
            "FROM strategy_memory WHERE "
            + " AND ".join(clauses)
            + " ORDER BY verification_level DESC, created_at DESC LIMIT ?"
        )
        params.append(query.candidate_limit)
        query_vector = self.embedder.embed(query.text)
        with self._lock:
            rows = self._connection.execute(sql, params).fetchall()
        filtered_rows: list[sqlite3.Row] = []
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            if any(metadata.get(key) != value for key, value in query.metadata_equals.items()):
                continue
            filtered_rows.append(row)
        similarities = cosine_similarities_float32_blobs(
            query_vector,
            [bytes(row["embedding"]) for row in filtered_rows],
            dimensions=self.embedder.dimensions,
        )
        ranked_rows: list[tuple[float, int, str, str]] = []
        for row, raw_similarity in zip(filtered_rows, similarities, strict=True):
            similarity = max(-1.0, min(1.0, raw_similarity))
            if similarity < query.min_similarity:
                continue
            ranked_rows.append(
                (
                    similarity,
                    int(row["verification_level"]),
                    str(row["created_at"]),
                    str(row["record_json"]),
                )
            )
        ranked_rows.sort(
            key=lambda item: (item[0], item[1], item[2]),
            reverse=True,
        )
        return [
            StrategyMemoryMatch(
                record=StrategyMemoryRecord.model_validate_json(record_json),
                similarity=similarity,
            )
            for similarity, _, _, record_json in ranked_rows[: query.top_k]
        ]

    def count(self) -> int:
        with self._lock:
            row = self._connection.execute("SELECT COUNT(*) AS n FROM strategy_memory").fetchone()
        return int(row["n"])

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @staticmethod
    def _embedding_text(record: StrategyMemoryRecord) -> str:
        return "\n".join(
            [
                record.problem_text,
                record.claim,
                record.strategy_name,
                record.strategy_description,
                "tools: " + ", ".join(sorted(record.tools)),
                "tags: " + ", ".join(sorted(record.tags)),
            ]
        )
