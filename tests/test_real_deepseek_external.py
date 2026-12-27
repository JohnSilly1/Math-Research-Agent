from __future__ import annotations

import asyncio
import os

import pytest
from pydantic import BaseModel, ConfigDict, Field

from math_research_agent.llm.deepseek_provider import DeepSeekProvider

pytestmark = pytest.mark.external


class ExternalContract(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = Field(ge=7, le=7)


def test_real_deepseek_json_contract() -> None:
    if os.getenv("MRA_RUN_EXTERNAL_DEEPSEEK_TESTS") != "1":
        pytest.skip("Set MRA_RUN_EXTERNAL_DEEPSEEK_TESTS=1 for a paid/live API test.")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    model = os.getenv("DEEPSEEK_MODEL")
    if not api_key or not model:
        pytest.skip("DEEPSEEK_API_KEY and DEEPSEEK_MODEL are required.")

    provider = DeepSeekProvider(
        api_key,
        model=model,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0.0,
        max_tokens=128,
        timeout_seconds=60.0,
        max_retries=0,
        max_api_requests=1,
        thinking_mode="model-default",
        json_mode=os.getenv("MRA_DEEPSEEK_JSON_MODE", "prompt-only"),
    )
    try:
        result = asyncio.run(
            provider.complete_json(
                "Return the integer seven in the required field.",
                ExternalContract,
            )
        )
    finally:
        provider.close()

    assert result.value == 7
    assert provider.usage_snapshot().api_requests == 1
