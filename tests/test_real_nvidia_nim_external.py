from __future__ import annotations

import asyncio
import os

import pytest
from pydantic import BaseModel, ConfigDict

from math_research_agent.llm.nvidia_nim_provider import NVIDIANIMProvider

pytestmark = pytest.mark.external


class LivePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


def test_real_nvidia_nim_json_contract() -> None:
    if os.getenv("MRA_RUN_EXTERNAL_NVIDIA_TESTS") != "1":
        pytest.skip("Set MRA_RUN_EXTERNAL_NVIDIA_TESTS=1 to enable a billed/live NIM request.")
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    model = os.getenv("NVIDIA_NIM_MODEL", "").strip()
    if not api_key or not model:
        pytest.skip("NVIDIA_API_KEY and NVIDIA_NIM_MODEL are required.")

    provider = NVIDIANIMProvider(
        api_key,
        model=model,
        base_url=os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        temperature=0.0,
        max_tokens=128,
        max_retries=0,
        max_api_requests=1,
        json_mode="auto",
    )
    try:
        result = asyncio.run(
            provider.complete_json("Return a JSON object with value equal to 7.", LivePayload)
        )
    finally:
        provider.close()
    assert result.value == 7
