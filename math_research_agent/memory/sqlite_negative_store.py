from __future__ import annotations

import json
import sqlite3
import struct
import threading
from pathlib import Path

from math_research_agent.core.schemas import FailurePattern, FailurePatternMatch
from math_research_agent.memory.embedding import (
    EmbeddingProvider,
    MathNormalizedHashEmbedder,
    cosine_similarities_float32_blobs,
    embed_many,
)
from math_research_agent.memory.schemas import FailurePatternQuery


class SQLiteNegativeKnowledgeMemory:
    """Hybrid SQLite/vector store for structured mathematical failure patterns."""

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
                CREATE TABLE IF NOT EXISTS failure_patterns (
                    id TEXT PRIMARY KEY,
                    domain TEXT NOT NULL,
                    claim_kind TEXT NOT NULL,
                    failure_mode TEXT NOT NULL,
                    critic_issue_type TEXT NOT NULL,
                    embedder_id TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    metadata_json TEXT NOT NULL,
                    pattern_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_failure_patterns_domain_kind
                    ON failure_patterns(domain, claim_kind);
                CREATE INDEX IF NOT EXISTS idx_failure_patterns_mode
                    ON failure_patterns(failure_mode);
                CREATE INDEX IF NOT EXISTS idx_failure_patterns_issue
                    ON failure_patterns(critic_issue_type);
                CREATE TABLE IF NOT EXISTS failure_pattern_tools (
                    pattern_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    PRIMARY KEY (pattern_id, tool),
                    FOREIGN KEY (pattern_id) REFERENCES failure_patterns(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_failure_pattern_tools_tool
                    ON failure_pattern_tools(tool);
                CREATE TABLE IF NOT EXISTS failure_pattern_tags (
                    pattern_id TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    PRIMARY KEY (pattern_id, tag),
                    FOREIGN KEY (pattern_id) REFERENCES failure_patterns(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_failure_pattern_tags_tag
                    ON failure_pattern_tags(tag);
                """
            )

    def remember_failure(self, pattern: FailurePattern) -> str:
        return self.remember_failures([pattern])[0]

    def remember_failures(self, patterns: list[FailurePattern]) -> list[str]:
        if not patterns:
            return []
        vectors = embed_many(
            self.embedder,
            [self._embedding_text(pattern) for pattern in patterns],
        )
        with self._lock, self._connection:
            for pattern, vector in zip(patterns, vectors, strict=True):
                self._remember_failure_unlocked(pattern, vector)
        return [pattern.id for pattern in patterns]

    def _remember_failure_unlocked(
        self,
        pattern: FailurePattern,
        vector: list[float],
    ) -> None:
        blob = struct.pack(f"<{len(vector)}f", *vector)
        pattern_json = json.dumps(
            pattern.model_dump(mode="json"), ensure_ascii=False, sort_keys=True
        )
        metadata_json = json.dumps(pattern.metadata, ensure_ascii=False, sort_keys=True)
        self._connection.execute(
            """
            INSERT INTO failure_patterns(
                id, domain, claim_kind, failure_mode, critic_issue_type,
                embedder_id, embedding_dim, embedding, metadata_json,
                pattern_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                domain=excluded.domain,
                claim_kind=excluded.claim_kind,
                failure_mode=excluded.failure_mode,
                critic_issue_type=excluded.critic_issue_type,
                embedder_id=excluded.embedder_id,
                embedding_dim=excluded.embedding_dim,
                embedding=excluded.embedding,
                metadata_json=excluded.metadata_json,
                pattern_json=excluded.pattern_json,
                created_at=excluded.created_at
            """,
            (
                pattern.id,
                pattern.domain.value,
                pattern.claim_kind,
                pattern.failure_mode,
                pattern.critic_issue_type,
                self.embedder.model_id,
                self.embedder.dimensions,
                blob,
                metadata_json,
                pattern_json,
                pattern.created_at.isoformat(),
            ),
        )
        self._connection.execute(
            "DELETE FROM failure_pattern_tools WHERE pattern_id = ?", (pattern.id,)
        )
        self._connection.execute(
            "DELETE FROM failure_pattern_tags WHERE pattern_id = ?", (pattern.id,)
        )
        self._connection.executemany(
            "INSERT OR IGNORE INTO failure_pattern_tools(pattern_id, tool) VALUES (?, ?)",
            [(pattern.id, tool) for tool in sorted(set(pattern.tools_tried))],
        )
        self._connection.executemany(
            "INSERT OR IGNORE INTO failure_pattern_tags(pattern_id, tag) VALUES (?, ?)",
            [(pattern.id, tag) for tag in sorted(set(pattern.tags))],
        )

    def search_failures(self, query: FailurePatternQuery) -> list[FailurePatternMatch]:
        clauses = ["embedding_dim = ?", "embedder_id = ?"]
        params: list[object] = [self.embedder.dimensions, self.embedder.model_id]
        if query.domain is not None:
            clauses.append("domain = ?")
            params.append(query.domain.value)
        self._append_in_filter(clauses, params, "claim_kind", query.claim_kinds)
        self._append_in_filter(clauses, params, "failure_mode", query.failure_modes)
        self._append_in_filter(
            clauses, params, "critic_issue_type", query.critic_issue_types
        )
        for tool in sorted(set(query.required_tools)):
            clauses.append(
                "EXISTS (SELECT 1 FROM failure_pattern_tools t "
                "WHERE t.pattern_id = failure_patterns.id AND t.tool = ?)"
            )
            params.append(tool)
        for tag in sorted(set(query.required_tags)):
            clauses.append(
                "EXISTS (SELECT 1 FROM failure_pattern_tags g "
                "WHERE g.pattern_id = failure_patterns.id AND g.tag = ?)"
            )
            params.append(tag)
        sql = (
            "SELECT pattern_json, metadata_json, embedding, embedding_dim, created_at "
            "FROM failure_patterns WHERE "
            + " AND ".join(clauses)
            + " ORDER BY created_at DESC LIMIT ?"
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
        ranked_rows: list[tuple[float, str, str]] = []
        for row, raw_similarity in zip(filtered_rows, similarities, strict=True):
            similarity = max(-1.0, min(1.0, raw_similarity))
            if similarity < query.min_similarity:
                continue
            ranked_rows.append(
                (similarity, str(row["created_at"]), str(row["pattern_json"]))
            )
        ranked_rows.sort(
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )
        return [
            FailurePatternMatch(
                pattern=FailurePattern.model_validate_json(pattern_json),
                similarity=similarity,
            )
            for similarity, _, pattern_json in ranked_rows[: query.top_k]
        ]

    def count_failures(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS n FROM failure_patterns"
            ).fetchone()
        return int(row["n"])

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @staticmethod
    def _append_in_filter(
        clauses: list[str],
        params: list[object],
        column: str,
        values: list[str],
    ) -> None:
        if not values:
            return
        placeholders = ",".join("?" for _ in values)
        clauses.append(f"{column} IN ({placeholders})")
        params.extend(values)

    @staticmethod
    def _embedding_text(pattern: FailurePattern) -> str:
        return "\n".join(
            [
                pattern.claim_kind,
                pattern.attempted_strategy,
                pattern.failure_mode,
                pattern.critic_issue_type,
                pattern.why_it_failed,
                pattern.avoidance_guidance,
                "tools: " + ", ".join(sorted(pattern.tools_tried)),
                "tags: " + ", ".join(sorted(pattern.tags)),
            ]
        )
