from __future__ import annotations

import email.utils
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Mapping

from math_research_agent.literature.schemas import ArxivPaper


class ArxivClient:
    """Small, polite arXiv Atom client with bounded responses and retries.

    Retrieved papers are planning priors only. They are not evidence for a mathematical
    claim and must never raise a verification level.
    """

    endpoint = "https://export.arxiv.org/api/query"
    atom_namespace = "http://www.w3.org/2005/Atom"

    def __init__(
        self,
        *,
        user_agent: str = "math-research-agent/0.9 (+local research tool)",
        timeout_seconds: float = 30.0,
        minimum_interval_seconds: float = 3.0,
        max_response_bytes: int = 5_000_000,
        max_retries: int = 2,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if minimum_interval_seconds < 0:
            raise ValueError("minimum_interval_seconds must be >= 0")
        if max_response_bytes < 1_000:
            raise ValueError("max_response_bytes must be >= 1000")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.minimum_interval_seconds = minimum_interval_seconds
        self.max_response_bytes = max_response_bytes
        self.max_retries = max_retries
        self._last_request_at = 0.0

    def search(
        self,
        query: str,
        *,
        start: int = 0,
        max_results: int = 10,
        sort_by: str = "relevance",
        sort_order: str = "descending",
    ) -> list[ArxivPaper]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if start < 0:
            raise ValueError("start must be >= 0")
        if not 1 <= max_results <= 100:
            raise ValueError("max_results must be between 1 and 100")
        if sort_by not in {"relevance", "lastUpdatedDate", "submittedDate"}:
            raise ValueError("Unsupported arXiv sort_by value.")
        if sort_order not in {"ascending", "descending"}:
            raise ValueError("Unsupported arXiv sort_order value.")

        params = urllib.parse.urlencode(
            {
                "search_query": query,
                "start": start,
                "max_results": max_results,
                "sortBy": sort_by,
                "sortOrder": sort_order,
            }
        )
        request = urllib.request.Request(
            f"{self.endpoint}?{params}",
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/atom+xml, application/xml;q=0.9",
            },
            method="GET",
        )
        payload = self._request_with_retries(request)
        return self.parse_atom(payload)

    def _request_with_retries(self, request: urllib.request.Request) -> bytes:
        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_limit()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    content_type = response.headers.get("Content-Type", "")
                    if "xml" not in content_type and "atom" not in content_type:
                        raise ValueError(f"Unexpected arXiv content type: {content_type!r}")
                    payload = response.read(self.max_response_bytes + 1)
                    if len(payload) > self.max_response_bytes:
                        raise ValueError("arXiv response exceeded the configured size limit.")
                    return payload
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code <= 599
                if not retryable or attempt >= self.max_retries:
                    raise
                time.sleep(self._retry_delay(exc.headers, attempt))
            except urllib.error.URLError:
                if attempt >= self.max_retries:
                    raise
                time.sleep(min(2.0**attempt, 10.0))
        raise RuntimeError("Unreachable retry loop state.")

    def _wait_for_rate_limit(self) -> None:
        now = time.monotonic()
        remaining = self.minimum_interval_seconds - (now - self._last_request_at)
        if remaining > 0:
            time.sleep(remaining)
        self._last_request_at = time.monotonic()

    @staticmethod
    def _retry_delay(headers: Mapping[str, str], attempt: int) -> float:
        retry_after = headers.get("Retry-After")
        if retry_after:
            try:
                return min(max(float(retry_after), 0.0), 60.0)
            except ValueError:
                parsed = email.utils.parsedate_to_datetime(retry_after)
                if parsed is not None:
                    return min(max((parsed - datetime.now(parsed.tzinfo)).total_seconds(), 0.0), 60.0)
        return min(2.0**attempt, 10.0)

    @classmethod
    def parse_atom(cls, payload: bytes | str) -> list[ArxivPaper]:
        raw = payload.encode("utf-8") if isinstance(payload, str) else payload
        if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
            raise ValueError("DTD/entity declarations are not accepted in arXiv payloads.")
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise ValueError("Invalid arXiv Atom XML.") from exc

        ns = {"atom": cls.atom_namespace}
        papers: list[ArxivPaper] = []
        for entry in root.findall("atom:entry", ns):
            entry_url = cls._text(entry.find("atom:id", ns))
            title = cls._normalize_space(cls._text(entry.find("atom:title", ns)))
            abstract = cls._normalize_space(cls._text(entry.find("atom:summary", ns)))
            if not entry_url or not title or not abstract:
                continue
            authors = [
                cls._normalize_space(cls._text(author.find("atom:name", ns)))
                for author in entry.findall("atom:author", ns)
            ]
            authors = [author for author in authors if author]
            categories = sorted(
                {
                    term
                    for category in entry.findall("atom:category", ns)
                    if (term := category.attrib.get("term", "").strip())
                }
            )
            links = entry.findall("atom:link", ns)
            pdf_url = next(
                (
                    link.attrib.get("href")
                    for link in links
                    if link.attrib.get("title") == "pdf"
                    or link.attrib.get("type") == "application/pdf"
                ),
                None,
            )
            paper_id = entry_url.rstrip("/").split("/")[-1]
            papers.append(
                ArxivPaper(
                    id=paper_id,
                    title=title,
                    abstract=abstract,
                    published=cls._parse_datetime(cls._text(entry.find("atom:published", ns))),
                    updated=cls._parse_datetime(cls._text(entry.find("atom:updated", ns))),
                    authors=authors,
                    categories=categories,
                    entry_url=entry_url,
                    pdf_url=pdf_url,
                )
            )
        return papers

    @staticmethod
    def _text(element: ET.Element | None) -> str:
        return "" if element is None or element.text is None else element.text.strip()

    @staticmethod
    def _normalize_space(value: str) -> str:
        return " ".join(value.split())

    @staticmethod
    def _parse_datetime(value: str) -> datetime | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
