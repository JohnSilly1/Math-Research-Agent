from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from math_research_agent.llm.request_policy import current_llm_request_policy

T = TypeVar("T", bound=BaseModel)


class OllamaProvider:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout_seconds: float = 30.0,
        retries: int = 1,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.retries = retries

    async def complete_text(self, prompt: str) -> str:
        return await asyncio.to_thread(self._complete_text_sync, prompt)

    async def complete_json(self, prompt: str, schema: type[T]) -> T:
        response_text = await asyncio.to_thread(self._complete_text_sync, prompt, "json")
        try:
            payload = json.loads(response_text)
            return schema.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError("Ollama returned invalid structured output.") from exc

    def _complete_text_sync(self, prompt: str, response_format: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if response_format is not None:
            payload["format"] = response_format

        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        policy = current_llm_request_policy()
        timeout_seconds = (
            min(self.timeout_seconds, policy.timeout_seconds)
            if policy is not None and policy.timeout_seconds is not None
            else self.timeout_seconds
        )
        last_error: urllib.error.URLError | TimeoutError | None = None
        for _attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                    response_payload = json.loads(response.read().decode("utf-8"))
                model_response = response_payload.get("response")
                if not isinstance(model_response, str):
                    raise ValueError("Ollama response did not contain a text response.")
                return model_response
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc

        raise RuntimeError("Ollama request failed.") from last_error
