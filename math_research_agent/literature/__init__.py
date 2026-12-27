"""Literature retrieval used only as planning context, never mathematical evidence."""

from math_research_agent.literature.analogy import (
    AnalogyAssessment,
    AnalogyProposal,
    CrossDomainAnalogyEngine,
    StructuralSignature,
)
from math_research_agent.literature.arxiv import ArxivClient
from math_research_agent.literature.schemas import ArxivPaper, LiteratureMatch
from math_research_agent.literature.store import SQLiteLiteratureStore

__all__ = [
    "AnalogyAssessment",
    "AnalogyProposal",
    "ArxivClient",
    "ArxivPaper",
    "CrossDomainAnalogyEngine",
    "LiteratureMatch",
    "SQLiteLiteratureStore",
    "StructuralSignature",
]
