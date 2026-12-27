from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class MockLLMProvider:
    def __init__(
        self,
        text_responses: Sequence[str] | None = None,
        json_responses: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self._text_responses = list(text_responses or [""])
        self._json_responses = dict(json_responses or {})
        self._text_index = 0

    async def complete_text(self, prompt: str) -> str:
        if not self._text_responses:
            raise ValueError("MockLLMProvider has no text responses configured.")
        response = self._text_responses[min(self._text_index, len(self._text_responses) - 1)]
        self._text_index += 1
        return response

    async def complete_json(self, prompt: str, schema: type[T]) -> T:
        data = self._json_responses.get(schema.__name__)
        if data is None:
            raise ValueError(f"MockLLMProvider has no JSON response for {schema.__name__}.")
        return schema.model_validate(data)
