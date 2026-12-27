from __future__ import annotations

from datetime import datetime

from pydantic import Field

from math_research_agent.core.schemas import StrictBaseModel


class ArxivPaper(StrictBaseModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    abstract: str = Field(min_length=1)
    published: datetime | None = None
    updated: datetime | None = None
    authors: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    entry_url: str = Field(min_length=1)
    pdf_url: str | None = None

    @property
    def retrieval_text(self) -> str:
        category_text = " ".join(self.categories)
        return f"{self.title}. {self.abstract} {category_text}".strip()


class LiteratureMatch(StrictBaseModel):
    paper: ArxivPaper
    similarity: float = Field(ge=-1.0, le=1.0)
    planning_context_only: bool = True
