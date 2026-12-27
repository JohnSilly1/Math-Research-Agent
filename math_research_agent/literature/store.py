from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

from math_research_agent.literature.schemas import ArxivPaper, LiteratureMatch
from math_research_agent.memory.embedding import (
    EmbeddingProvider,
    MathNormalizedHashEmbedder,
    cosine_similarity,
    embed_many,
)


class SQLiteLiteratureStore:
    """Dedicated paper index; it is intentionally separate from strategy memory."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.embedder = embedder or MathNormalizedHashEmbedder()
        self.connection = sqlite3.connect(str(path))
        self.connection.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS literature_papers (
                id TEXT PRIMARY KEY,
                paper_json TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_model TEXT NOT NULL,
                embedding_dim INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS analogy_proposals (
                analogy_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        self.connection.commit()

    def upsert_many(self, papers: list[ArxivPaper]) -> int:
        if not papers:
            return 0
        vectors = embed_many(self.embedder, [paper.retrieval_text for paper in papers])
        rows = [
            (
                paper.id,
                paper.model_dump_json(),
                self._pack(vector),
                self.embedder.model_id,
                self.embedder.dimensions,
            )
            for paper, vector in zip(papers, vectors, strict=True)
        ]
        with self.connection:
            self.connection.executemany(
                """
                INSERT INTO literature_papers
                    (id, paper_json, embedding, embedding_model, embedding_dim)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    paper_json=excluded.paper_json,
                    embedding=excluded.embedding,
                    embedding_model=excluded.embedding_model,
                    embedding_dim=excluded.embedding_dim
                """,
                rows,
            )
        return len(rows)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_limit: int = 2_000,
        required_category: str | None = None,
        min_similarity: float = -1.0,
        excluded_domain: str | None = None,
    ) -> list[LiteratureMatch]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if candidate_limit < top_k:
            raise ValueError("candidate_limit must be >= top_k")
        query_vector = self.embedder.embed(query)
        rows = self.connection.execute(
            """
            SELECT paper_json, embedding, embedding_model, embedding_dim
            FROM literature_papers
            LIMIT ?
            """,
            (candidate_limit,),
        ).fetchall()
        matches: list[LiteratureMatch] = []
        for row in rows:
            if row["embedding_model"] != self.embedder.model_id:
                continue
            if int(row["embedding_dim"]) != self.embedder.dimensions:
                continue
            paper = ArxivPaper.model_validate_json(row["paper_json"])
            if required_category and required_category not in paper.categories:
                continue
            if excluded_domain is not None:
                # Local import avoids a module cycle at import time.
                from math_research_agent.literature.analogy import infer_paper_domain

                if infer_paper_domain(paper) == excluded_domain:
                    continue
            vector = self._unpack(row["embedding"], self.embedder.dimensions)
            similarity = cosine_similarity(query_vector, vector)
            if similarity < min_similarity:
                continue
            matches.append(LiteratureMatch(paper=paper, similarity=similarity))
        matches.sort(key=lambda match: (-match.similarity, match.paper.id))
        return matches[:top_k]

    def save_analogy_payload(self, analogy_id: str, payload: dict) -> None:
        import json

        if not analogy_id.strip():
            raise ValueError("analogy_id must not be empty")
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO analogy_proposals (analogy_id, payload_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(analogy_id) DO UPDATE SET
                  payload_json=excluded.payload_json,
                  updated_at=CURRENT_TIMESTAMP
                """,
                (analogy_id, json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)),
            )

    def iter_analogy_payloads(self):
        import json

        rows = self.connection.execute(
            "SELECT payload_json FROM analogy_proposals ORDER BY updated_at, analogy_id"
        )
        for row in rows:
            payload = json.loads(row["payload_json"])
            if isinstance(payload, dict):
                yield payload

    def count(self) -> int:
        row = self.connection.execute("SELECT COUNT(*) AS count FROM literature_papers").fetchone()
        return int(row["count"])

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _pack(vector: list[float]) -> bytes:
        return struct.pack(f"<{len(vector)}f", *vector)

    @staticmethod
    def _unpack(payload: bytes, dimensions: int) -> list[float]:
        expected = 4 * dimensions
        if len(payload) != expected:
            raise ValueError("Stored literature embedding has an invalid byte length.")
        return list(struct.unpack(f"<{dimensions}f", payload))
