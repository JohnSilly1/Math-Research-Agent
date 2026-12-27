from __future__ import annotations

import argparse
import asyncio
from collections import deque
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

from math_research_agent.llm.cli import add_llm_provider_arguments, build_llm_provider
from math_research_agent.llm.nvidia_nim_provider import NVIDIANIMProvider


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


class FakeCompletions:
    def __init__(self, responses) -> None:
        self.responses = deque(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.popleft()


class FakeClient:
    def __init__(self, responses) -> None:
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)

    def close(self) -> None:
        return None


def response(content: str) -> dict:
    return {
        "id": "nim-response",
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def test_nvidia_nim_provider_uses_openai_compatible_contract() -> None:
    client = FakeClient([response('{"value": 12}')])
    provider = NVIDIANIMProvider(
        "nvapi-test",
        model="publisher/model-id",
        client=client,
        json_mode="response-format",
    )

    result = asyncio.run(provider.complete_json("return payload", Payload))

    assert result.value == 12
    call = client.completions.calls[0]
    assert call["model"] == "publisher/model-id"
    assert call["response_format"] == {"type": "json_object"}
    assert provider.name == "nvidia-nim-openai-compatible"
    assert provider.usage_snapshot().api_requests == 1


def test_nvidia_cli_builds_provider_from_environment(monkeypatch) -> None:
    parser = argparse.ArgumentParser()
    add_llm_provider_arguments(parser)
    args = parser.parse_args(
        [
            "--llm-provider",
            "nvidia-nim",
            "--nvidia-model",
            "publisher/model-id",
            "--nvidia-max-retries",
            "0",
            "--nvidia-max-api-requests",
            "7",
        ]
    )
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(
        NVIDIANIMProvider,
        "_build_client",
        classmethod(lambda cls, **kwargs: FakeClient([])),
    )

    provider = build_llm_provider(args)

    assert isinstance(provider, NVIDIANIMProvider)
    assert provider.model == "publisher/model-id"
    assert provider.base_url == "https://integrate.api.nvidia.com/v1"
    assert provider.max_api_requests == 7


def test_nvidia_cli_requires_exact_model(monkeypatch) -> None:
    parser = argparse.ArgumentParser()
    add_llm_provider_arguments(parser)
    args = parser.parse_args(["--llm-provider", "nvidia-nim"])
    monkeypatch.delenv("NVIDIA_NIM_MODEL", raising=False)

    with pytest.raises(ValueError, match="NVIDIA_NIM_MODEL"):
        build_llm_provider(args)
