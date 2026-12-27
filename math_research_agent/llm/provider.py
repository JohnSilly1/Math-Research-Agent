from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMProvider(Protocol):
    async def complete_text(self, prompt: str) -> str:
        """Return unstructured text from a model."""

    async def complete_json(self, prompt: str, schema: type[T]) -> T:
        """Return schema-validated structured data from a model."""
