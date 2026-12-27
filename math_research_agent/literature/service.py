from __future__ import annotations

from math_research_agent.literature.arxiv import ArxivClient
from math_research_agent.literature.schemas import LiteratureMatch
from math_research_agent.literature.store import SQLiteLiteratureStore


class LiteratureService:
    def __init__(self, client: ArxivClient, store: SQLiteLiteratureStore) -> None:
        self.client = client
        self.store = store

    def sync_query(self, query: str, *, max_results: int = 25) -> int:
        papers = self.client.search(query, max_results=max_results)
        return self.store.upsert_many(papers)

    def recall_for_planning(
        self,
        target_claim: str,
        *,
        top_k: int = 3,
        min_similarity: float = 0.0,
    ) -> list[LiteratureMatch]:
        return self.store.search(
            target_claim,
            top_k=top_k,
            min_similarity=min_similarity,
        )
