from __future__ import annotations

from datetime import UTC

import pytest

from math_research_agent.literature.arxiv import ArxivClient
from math_research_agent.literature.store import SQLiteLiteratureStore

pytestmark = pytest.mark.unit

ATOM = b'''<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>https://arxiv.org/abs/2401.01234v2</id>
    <updated>2024-02-02T12:00:00Z</updated>
    <published>2024-01-03T12:00:00Z</published>
    <title>  Formal proof search\n for arithmetic  </title>
    <summary>We study proof search with symbolic verification.</summary>
    <author><name>Alice Example</name></author>
    <category term="math.LO"/>
    <link title="pdf" href="https://arxiv.org/pdf/2401.01234v2" type="application/pdf"/>
  </entry>
</feed>
'''


def test_arxiv_atom_parser_is_defensive_and_complete() -> None:
    papers = ArxivClient.parse_atom(ATOM)

    assert len(papers) == 1
    paper = papers[0]
    assert paper.id == "2401.01234v2"
    assert paper.title == "Formal proof search for arithmetic"
    assert paper.categories == ["math.LO"]
    assert paper.published is not None and paper.published.tzinfo == UTC
    assert paper.pdf_url == "https://arxiv.org/pdf/2401.01234v2"


def test_arxiv_parser_rejects_entity_declarations() -> None:
    with pytest.raises(ValueError):
        ArxivClient.parse_atom(b"<!DOCTYPE x [<!ENTITY e 'boom'>]><feed />")


def test_literature_store_is_separate_and_searchable() -> None:
    paper = ArxivClient.parse_atom(ATOM)[0]
    store = SQLiteLiteratureStore(":memory:")
    try:
        assert store.upsert_many([paper]) == 1
        matches = store.search("symbolic arithmetic proof search", top_k=1)
        assert len(matches) == 1
        assert matches[0].paper.id == paper.id
        assert matches[0].planning_context_only is True
    finally:
        store.close()
