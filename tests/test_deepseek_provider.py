from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

from math_research_agent.llm.call_context import bind_llm_call_context
from math_research_agent.llm.request_policy import LLMRequestPolicy, bind_llm_request_policy
from math_research_agent.llm.deepseek_provider import (
    DeepSeekProvider,
    DeepSeekRequestBudgetExceeded,
    DeepSeekResponseError,
)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


class FakeCompletions:
    def __init__(self, responses) -> None:
        self.responses = deque(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.popleft()
        if isinstance(response, BaseException):
            raise response
        return response


class FakeClient:
    def __init__(self, responses) -> None:
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeBadRequest(RuntimeError):
    status_code = 400


def _response(
    content: str,
    *,
    reasoning: str = "",
    finish_reason: str = "stop",
    prompt_tokens: int = 11,
    completion_tokens: int = 7,
    reasoning_tokens: int = 3,
    cached_tokens: int = 2,
):
    return {
        "id": "resp-1",
        "choices": [
            {
                "message": {
                    "content": content,
                    "reasoning_content": reasoning,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def test_complete_json_strips_thinking_and_extracts_balanced_object() -> None:
    trace = "internal reasoning that must not reach agent logic"
    client = FakeClient(
        [
            _response(
                '<think>draft</think> explanatory prefix {"value": 7} trailing text',
                reasoning=trace,
            )
        ]
    )
    provider = DeepSeekProvider(
        "test-key",
        model="configured-model-id",
        client=client,
        json_mode="response-format",
    )

    result = asyncio.run(provider.complete_json("return data", Payload))

    assert result.value == 7
    assert client.completions.calls[0]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in client.completions.calls[0]["messages"][0]["content"]
    usage = provider.usage_snapshot()
    assert usage.api_requests == 1
    assert usage.prompt_tokens == 11
    assert usage.completion_tokens == 7
    assert usage.reasoning_tokens == 3
    assert usage.cached_prompt_tokens == 2
    record = provider.call_records[0]
    assert record.reasoning_chars == len(trace)
    assert record.reasoning_digest == hashlib.sha256(trace.encode()).hexdigest()
    assert not hasattr(record, "reasoning_content")
    assert record.contract_validated is True


def test_call_context_survives_asyncio_to_thread_provider_boundary() -> None:
    client = FakeClient([_response('{"value": 7}')])
    provider = DeepSeekProvider("test-key", model="model", client=client)
    caller_thread = threading.get_ident()

    with bind_llm_call_context("swarm-1"):
        result = asyncio.run(provider.complete_json("return data", Payload))

    assert result.value == 7
    record = provider.call_records[0]
    assert record.context_id == "swarm-1"
    assert record.thread_id != caller_thread


def test_invalid_json_is_not_returned_and_usage_is_still_accounted() -> None:
    client = FakeClient([_response("not-json")])
    provider = DeepSeekProvider("test-key", model="model", client=client)

    with pytest.raises(DeepSeekResponseError):
        asyncio.run(provider.complete_json("return data", Payload))

    assert provider.usage_snapshot().total_tokens == 18
    assert provider.call_records[0].contract_validated is False


def test_empty_content_recovers_only_schema_valid_json_from_reasoning_channel() -> None:
    client = FakeClient(
        [
            _response(
                "",
                reasoning=(
                    'analysis with an irrelevant object {"draft": true} before '
                    'the final answer {"value": 42} trailing text'
                ),
            )
        ]
    )
    provider = DeepSeekProvider("test-key", model="model", client=client)

    result = asyncio.run(provider.complete_json("return data", Payload))

    assert result.value == 42
    record = provider.call_records[0]
    assert record.answer_source == "reasoning_content_validated"
    assert record.empty_content is True
    assert record.content_chars == 0
    assert record.reasoning_chars > 0
    assert record.contract_validated is True


def test_empty_content_does_not_blindly_promote_non_json_reasoning() -> None:
    client = FakeClient(
        [
            _response(
                "",
                reasoning="I explored several possibilities but produced no final object.",
                finish_reason="length",
            )
        ]
    )
    provider = DeepSeekProvider("test-key", model="model", client=client)

    with pytest.raises(DeepSeekResponseError) as exc_info:
        asyncio.run(provider.complete_json("return data", Payload))

    message = str(exc_info.value)
    assert "content_chars=0" in message
    assert "reasoning_chars=" in message
    assert "token_exhausted=true" in message
    record = provider.call_records[0]
    assert record.answer_source == "content"
    assert record.empty_content is True
    assert record.token_exhausted is True
    assert record.contract_validated is False


def test_auto_json_mode_retries_without_response_format_only_on_compatible_400() -> None:
    client = FakeClient(
        [
            FakeBadRequest("response_format json_object is unsupported"),
            _response('{"value": 9}'),
        ]
    )
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        json_mode="auto",
    )

    result = asyncio.run(provider.complete_json("return data", Payload))

    assert result.value == 9
    assert len(client.completions.calls) == 2
    assert "response_format" in client.completions.calls[0]
    assert "response_format" not in client.completions.calls[1]
    assert provider.usage_snapshot().api_requests == 2
    assert provider.call_records[0].response_format_fallback is True
    assert provider.call_records[0].json_mode_used == "prompt-only"


def test_request_cap_is_enforced_before_transport() -> None:
    client = FakeClient([_response("first"), _response("second")])
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        max_retries=0,
        max_api_requests=1,
    )

    assert asyncio.run(provider.complete_text("one")) == "first"
    with pytest.raises(DeepSeekRequestBudgetExceeded):
        asyncio.run(provider.complete_text("two"))

    assert len(client.completions.calls) == 1
    assert provider.usage_snapshot().api_requests == 1


def test_request_cap_rejects_hidden_sdk_retries() -> None:
    with pytest.raises(ValueError, match="max_retries must be 0"):
        DeepSeekProvider(
            "test-key",
            model="model",
            client=FakeClient([]),
            max_retries=2,
            max_api_requests=10,
        )


def test_explicit_thinking_body_and_token_parameter_are_configurable() -> None:
    client = FakeClient([_response("answer")])
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        thinking_mode="extra-body",
        thinking_budget_tokens=2048,
        token_parameter="max_completion_tokens",
    )

    asyncio.run(provider.complete_text("problem"))

    call = client.completions.calls[0]
    assert call["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 2048}
    }
    assert call["max_completion_tokens"] == 4096
    assert "max_tokens" not in call


def test_provider_bounds_concurrent_transport_calls() -> None:
    active = 0
    max_active = 0
    lock = threading.Lock()

    class SlowCompletions:
        def create(self, **kwargs):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.03)
            with lock:
                active -= 1
            return _response("ok", prompt_tokens=1, completion_tokens=1)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SlowCompletions()),
        close=lambda: None,
    )
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        max_concurrent_requests=2,
    )

    async def run_all() -> list[str]:
        return await asyncio.gather(
            *(provider.complete_text(f"p-{index}") for index in range(6))
        )

    assert asyncio.run(run_all()) == ["ok"] * 6
    assert 1 < max_active <= 2
    assert provider.usage_snapshot().api_requests == 6


def test_reasoning_callback_failure_does_not_break_valid_response() -> None:
    client = FakeClient([_response("ok", reasoning="trace")])

    def broken_callback(reasoning: str) -> None:
        raise RuntimeError(reasoning)

    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        reasoning_callback=broken_callback,
    )

    assert asyncio.run(provider.complete_text("problem")) == "ok"
    assert provider.call_records[0].reasoning_chars == 5


def test_cli_temperature_can_be_omitted_for_reasoning_model() -> None:
    import argparse

    from math_research_agent.llm.cli import add_llm_provider_arguments

    parser = argparse.ArgumentParser()
    add_llm_provider_arguments(parser)
    args = parser.parse_args(["--deepseek-temperature", "none"])

    assert args.deepseek_temperature is None


def test_reasoning_effort_is_explicit_opt_in_passthrough() -> None:
    client = FakeClient([_response("answer")])
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        reasoning_effort="max",
    )

    asyncio.run(provider.complete_text("problem"))

    assert client.completions.calls[0]["extra_body"] == {"reasoning_effort": "max"}


def test_reasoning_effort_combines_with_explicit_thinking_body() -> None:
    client = FakeClient([_response("answer")])
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        thinking_mode="extra-body",
        thinking_budget_tokens=2048,
        reasoning_effort="high",
    )

    asyncio.run(provider.complete_text("problem"))

    assert client.completions.calls[0]["extra_body"] == {
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "reasoning_effort": "high",
    }

class BatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int


class BatchPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[BatchItem]


def test_token_truncated_batch_recovers_only_complete_validated_members() -> None:
    truncated = '{"items":[{"value":7},{"value":'
    client = FakeClient([_response(truncated, finish_reason="length")])
    provider = DeepSeekProvider("test-key", model="model", client=client)

    result = asyncio.run(provider.complete_json("return a batch", BatchPayload))

    assert [item.value for item in result.items] == [7]
    record = provider.call_records[0]
    assert record.answer_source == "content_truncated_batch_validated"
    assert record.token_exhausted is True
    assert record.contract_validated is True


def test_token_truncated_batch_rejects_incomplete_first_member() -> None:
    client = FakeClient([_response('{"items":[{"value":', finish_reason="length")])
    provider = DeepSeekProvider("test-key", model="model", client=client)

    with pytest.raises(DeepSeekResponseError):
        asyncio.run(provider.complete_json("return a batch", BatchPayload))


def test_stage_request_policy_can_only_lower_provider_timeout() -> None:
    client = FakeClient([_response("answer")])
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        timeout_seconds=120.0,
    )

    with bind_llm_request_policy(
        LLMRequestPolicy(
            label="bounded-stage",
            max_tokens=512,
            timeout_seconds=7.5,
        )
    ):
        asyncio.run(provider.complete_text("problem"))

    call = client.completions.calls[0]
    assert call["timeout"] == 7.5
    assert call["max_tokens"] == 512
    record = provider.call_records[0]
    assert record.request_policy == "bounded-stage"
    assert record.timeout_seconds_used == 7.5


def test_stage_request_policy_cannot_raise_provider_timeout() -> None:
    client = FakeClient([_response("answer")])
    provider = DeepSeekProvider(
        "test-key",
        model="model",
        client=client,
        timeout_seconds=3.0,
    )

    with bind_llm_request_policy(
        LLMRequestPolicy(label="too-large", timeout_seconds=30.0)
    ):
        asyncio.run(provider.complete_text("problem"))

    assert client.completions.calls[0]["timeout"] == 3.0
