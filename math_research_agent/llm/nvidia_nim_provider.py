"""NVIDIA NIM OpenAI-compatible provider.

The exact model id is intentionally required from the caller because NVIDIA's catalog and model
aliases can change independently of this package. The adapter reuses the hardened transport,
JSON-contract validation, request budgeting, and telemetry implemented by DeepSeekProvider.
"""

from __future__ import annotations

from typing import Any

from math_research_agent.llm.deepseek_provider import (
    DeepSeekProvider,
    JSONMode,
    ThinkingMode,
    TokenParameter,
)


class NVIDIANIMProvider(DeepSeekProvider):
    """NVIDIA NIM through its OpenAI-compatible chat-completions endpoint."""

    name = "nvidia-nim-openai-compatible"
    provider_label = "NVIDIA NIM"

    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        temperature: float | None = 0.3,
        max_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        thinking_mode: ThinkingMode = "model-default",
        thinking_budget_tokens: int | None = None,
        json_mode: JSONMode = "auto",
        token_parameter: TokenParameter = "max_tokens",
        max_concurrent_requests: int = 3,
        max_api_requests: int | None = None,
        max_call_records: int = 1000,
        reasoning_callback: Any | None = None,
        client: Any | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            thinking_mode=thinking_mode,
            thinking_budget_tokens=thinking_budget_tokens,
            json_mode=json_mode,
            token_parameter=token_parameter,
            max_concurrent_requests=max_concurrent_requests,
            max_api_requests=max_api_requests,
            max_call_records=max_call_records,
            reasoning_callback=reasoning_callback,
            client=client,
        )
