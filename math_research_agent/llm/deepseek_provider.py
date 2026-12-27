"""OpenAI-compatible DeepSeek provider for Math Research Agent.

The adapter intentionally does not assume a particular current DeepSeek model id or a stable
vendor-specific thinking parameter. Callers choose the exact model id and thinking request mode.
Reasoning content is never returned to agent logic as an unvalidated answer.  For structured JSON
calls only, an otherwise empty answer channel may be recovered from ``reasoning_content`` when the
recovered object validates against the requested schema.  Only length and a digest are retained for
operational diagnostics.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, get_args, get_origin

from pydantic import BaseModel, ValidationError

from math_research_agent.llm.call_context import current_llm_call_context
from math_research_agent.llm.request_policy import resolve_request_policy
from math_research_agent.llm.telemetry import LLMUsageSnapshot

LOG = logging.getLogger("math_research_agent.llm.deepseek")

T = TypeVar("T", bound=BaseModel)
JSONMode = Literal["auto", "response-format", "prompt-only"]
ThinkingMode = Literal["model-default", "extra-body"]
TokenParameter = Literal["max_tokens", "max_completion_tokens"]
ReasoningEffort = Literal["low", "medium", "high", "max"]


class DeepSeekProviderError(RuntimeError):
    """Base error for provider setup, transport, and response failures."""


class DeepSeekRequestBudgetExceeded(DeepSeekProviderError):
    """Raised before a request when the configured hard request cap is exhausted."""


class DeepSeekResponseError(DeepSeekProviderError):
    """Raised when a successful API response cannot satisfy the requested contract."""


@dataclass(frozen=True, slots=True)
class DeepSeekCallRecord:
    operation: str
    model: str
    api_requests: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_prompt_tokens: int
    total_tokens: int
    finish_reason: str | None
    response_id: str | None
    response_digest: str
    thread_id: int = 0
    context_id: str | None = None
    answer_source: str = "content"
    content_chars: int = 0
    empty_content: bool = False
    token_exhausted: bool = False
    reasoning_chars: int = 0
    reasoning_digest: str | None = None
    json_mode_used: str | None = None
    response_format_fallback: bool = False
    contract_validated: bool = True
    request_policy: str | None = None
    reasoning_effort_used: str | None = None
    max_tokens_used: int = 0
    timeout_seconds_used: float | None = None


class DeepSeekProvider:
    """DeepSeek through an OpenAI-compatible chat-completions client.

    The project core is synchronous and the hypothesis swarm invokes providers from multiple
    worker threads. A synchronous OpenAI-compatible client is therefore called through
    ``asyncio.to_thread`` instead of sharing one ``AsyncOpenAI`` instance across event loops.

    ``model`` is mandatory so experiments never silently drift to a newly aliased vendor model.
    ``thinking_mode='model-default'`` sends no undocumented vendor parameter. Use
    ``thinking_mode='extra-body'`` only when the selected endpoint documents that request shape.
    """

    name = "deepseek-openai-compatible"
    provider_label = "DeepSeek"

    def __init__(
        self,
        api_key: str,
        *,
        model: str,
        base_url: str = "https://api.deepseek.com",
        temperature: float | None = 0.3,
        max_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        thinking_mode: ThinkingMode = "model-default",
        thinking_budget_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        json_mode: JSONMode = "auto",
        token_parameter: TokenParameter = "max_tokens",
        max_concurrent_requests: int = 3,
        max_api_requests: int | None = None,
        max_call_records: int = 1000,
        reasoning_callback: Callable[[str], None] | None = None,
        client: Any | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key must be a non-empty string")
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not base_url or not base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if temperature is not None and not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2 when provided")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be >= 1")
        if max_api_requests is not None and max_api_requests < 1:
            raise ValueError("max_api_requests must be >= 1 when provided")
        if max_api_requests is not None and max_retries != 0:
            raise ValueError(
                "max_retries must be 0 when max_api_requests is set, otherwise SDK-level "
                "retries can exceed the declared request cap"
            )
        if thinking_mode not in {"model-default", "extra-body"}:
            raise ValueError("unsupported thinking_mode")
        if json_mode not in {"auto", "response-format", "prompt-only"}:
            raise ValueError("unsupported json_mode")
        if token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("unsupported token_parameter")
        if max_call_records < 1:
            raise ValueError("max_call_records must be >= 1")
        if thinking_budget_tokens is not None and thinking_budget_tokens < 1:
            raise ValueError("thinking_budget_tokens must be >= 1 when provided")
        if reasoning_effort not in {None, "low", "medium", "high", "max"}:
            raise ValueError("unsupported reasoning_effort")

        self.model = model.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.temperature = temperature
        self.max_tokens = int(max_tokens)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.thinking_mode = thinking_mode
        self.thinking_budget_tokens = thinking_budget_tokens
        self.reasoning_effort = reasoning_effort
        self.json_mode = json_mode
        self.token_parameter = token_parameter
        self.max_api_requests = max_api_requests
        self.reasoning_callback = reasoning_callback

        self._client = client or self._build_client(
            api_key=api_key,
            base_url=self.base_url,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
        )
        self._request_semaphore = threading.BoundedSemaphore(max_concurrent_requests)
        self._state_lock = threading.Lock()
        self._usage = LLMUsageSnapshot()
        self._requests_reserved = 0
        self._call_records: deque[DeepSeekCallRecord] = deque(maxlen=max_call_records)

    @classmethod
    def _build_client(
        cls,
        *,
        api_key: str,
        base_url: str,
        timeout_seconds: float,
        max_retries: int,
    ) -> Any:
        try:
            import openai  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise ImportError(
                f"{cls.provider_label} provider requires the optional 'openai' package. "
                "Install with: pip install 'math-research-agent[deepseek]'"
            ) from exc
        client_type = getattr(openai, "OpenAI", None)
        if client_type is None:  # protects against legacy/incomplete namespace packages
            raise ImportError(
                f"The installed 'openai' package does not expose OpenAI for {cls.provider_label}. "
                "Install a current OpenAI Python SDK via the project's deepseek extra."
            )
        return client_type(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )

    async def complete_text(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        return await asyncio.to_thread(self._complete_text_sync, prompt)

    async def complete_json(self, prompt: str, schema: type[T]) -> T:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(schema, type) or not issubclass(schema, BaseModel):
            raise TypeError("schema must be a Pydantic BaseModel type")
        return await asyncio.to_thread(self._complete_json_sync, prompt, schema)

    def usage_snapshot(self) -> LLMUsageSnapshot:
        with self._state_lock:
            return self._usage

    @property
    def call_records(self) -> tuple[DeepSeekCallRecord, ...]:
        with self._state_lock:
            return tuple(self._call_records)

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()

    def _complete_text_sync(self, prompt: str) -> str:
        started = time.perf_counter()
        response = self._create_completion(
            prompt=prompt,
            operation="text",
            use_response_format=False,
        )
        content, reasoning = self._extract_message(response)
        valid = bool(content.strip())
        self._record_response(
            response,
            operation="text",
            api_requests=1,
            started=started,
            content=content,
            answer_text=content,
            answer_source="content",
            reasoning=reasoning,
            json_mode_used=None,
            response_format_fallback=False,
            contract_validated=valid,
        )
        if not valid:
            raise DeepSeekResponseError(f"{self.provider_label} returned an empty text response.")
        return content

    def _complete_json_sync(self, prompt: str, schema: type[T]) -> T:
        schema_json = json.dumps(
            schema.model_json_schema(),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        json_prompt = (
            f"{prompt}\n\n"
            "Return exactly one JSON object and no markdown or prose outside it. "
            f"Validate against this JSON Schema: {schema_json}"
        )
        requested_mode = self.json_mode
        use_response_format = requested_mode in {"auto", "response-format"}
        response_format_fallback = False
        api_requests = 1
        started = time.perf_counter()
        try:
            response = self._create_completion(
                prompt=json_prompt,
                operation="json",
                use_response_format=use_response_format,
            )
        except Exception as exc:
            if requested_mode != "auto" or not _looks_like_response_format_error(exc):
                raise
            response_format_fallback = True
            api_requests = 2
            response = self._create_completion(
                prompt=json_prompt,
                operation="json",
                use_response_format=False,
            )

        content, reasoning = self._extract_message(response)
        json_mode_used = (
            "prompt-only"
            if not use_response_format or response_format_fallback
            else "response-format"
        )
        answer_text = content
        answer_source = "content"
        try:
            validated = _validate_json_response(content, schema)
        except (json.JSONDecodeError, TypeError, ValueError, ValidationError) as exc:
            validated = None
            finish_reason = _finish_reason(response)
            token_exhausted = _is_token_exhaustion_finish(finish_reason)

            # A token-limited batch can contain one or more complete, schema-valid member
            # objects while only the outer list/object delimiters are truncated. Recover only
            # those complete members and rebuild the outer model through Pydantic validation.
            # No text is invented and no second API request is made.
            if token_exhausted and content.strip():
                try:
                    validated = _validate_truncated_batch_response(content, schema)
                    answer_text = content
                    answer_source = "content_truncated_batch_validated"
                except (json.JSONDecodeError, TypeError, ValueError, ValidationError):
                    validated = None

            # Some OpenAI-compatible reasoning endpoints expose the only usable structured
            # payload in ``reasoning_content`` while leaving ``content`` empty.  Do not blindly
            # forward the scratchpad: recover it only when it contains an object that validates
            # against the exact requested schema.
            if validated is None and not content.strip() and reasoning.strip():
                try:
                    validated = _validate_json_response(reasoning, schema)
                    answer_text = reasoning
                    answer_source = "reasoning_content_validated"
                except (json.JSONDecodeError, TypeError, ValueError, ValidationError):
                    validated = None

            if validated is not None:
                self._record_response(
                    response,
                    operation="json",
                    api_requests=api_requests,
                    started=started,
                    content=content,
                    answer_text=answer_text,
                    answer_source=answer_source,
                    reasoning=reasoning,
                    json_mode_used=json_mode_used,
                    response_format_fallback=response_format_fallback,
                    contract_validated=True,
                )
                return validated

            response_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            finish_reason = _finish_reason(response)
            token_exhausted = _is_token_exhaustion_finish(finish_reason)
            self._record_response(
                response,
                operation="json",
                api_requests=api_requests,
                started=started,
                content=content,
                answer_text=content,
                answer_source="content",
                reasoning=reasoning,
                json_mode_used=json_mode_used,
                response_format_fallback=response_format_fallback,
                contract_validated=False,
            )
            raise DeepSeekResponseError(
                f"{self.provider_label} returned output that did not match the requested JSON contract "
                f"(response_sha256={response_digest}, finish_reason={finish_reason!r}, "
                f"content_chars={len(content)}, reasoning_chars={len(reasoning)}, "
                f"token_exhausted={str(token_exhausted).lower()})."
            ) from exc

        self._record_response(
            response,
            operation="json",
            api_requests=api_requests,
            started=started,
            content=content,
            answer_text=answer_text,
            answer_source=answer_source,
            reasoning=reasoning,
            json_mode_used=json_mode_used,
            response_format_fallback=response_format_fallback,
            contract_validated=True,
        )
        return validated

    def _create_completion(
        self,
        *,
        prompt: str,
        operation: str,
        use_response_format: bool,
    ) -> Any:
        self._reserve_api_request()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        reasoning_effort, max_tokens, timeout_seconds, _ = resolve_request_policy(
            default_reasoning_effort=self.reasoning_effort,
            default_max_tokens=self.max_tokens,
            default_timeout_seconds=self.timeout_seconds,
        )
        kwargs[self.token_parameter] = max_tokens
        if timeout_seconds is not None:
            kwargs["timeout"] = timeout_seconds
        if use_response_format:
            kwargs["response_format"] = {"type": "json_object"}
        extra_body: dict[str, Any] = {}
        if self.thinking_mode == "extra-body":
            thinking: dict[str, Any] = {"type": "enabled"}
            if self.thinking_budget_tokens is not None:
                thinking["budget_tokens"] = self.thinking_budget_tokens
            extra_body["thinking"] = thinking
        if reasoning_effort is not None:
            # Stage-local policy can lower the effort for short structured tasks such as swarm
            # candidate generation while preserving the user's provider default elsewhere.
            extra_body["reasoning_effort"] = reasoning_effort
        if extra_body:
            kwargs["extra_body"] = extra_body

        with self._request_semaphore:
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as exc:
                LOG.warning(
                    "%s %s request failed: model=%s error_type=%s",
                    self.provider_label,
                    operation,
                    self.model,
                    type(exc).__name__,
                )
                raise DeepSeekProviderError(
                    f"{self.provider_label} {operation} request failed ({type(exc).__name__})."
                ) from exc

    def _reserve_api_request(self) -> None:
        with self._state_lock:
            if (
                self.max_api_requests is not None
                and self._requests_reserved >= self.max_api_requests
            ):
                raise DeepSeekRequestBudgetExceeded(
                    f"{self.provider_label} API request cap exhausted ({self.max_api_requests})."
                )
            self._requests_reserved += 1
            self._usage = LLMUsageSnapshot(
                api_requests=self._usage.api_requests + 1,
                prompt_tokens=self._usage.prompt_tokens,
                completion_tokens=self._usage.completion_tokens,
                reasoning_tokens=self._usage.reasoning_tokens,
                cached_prompt_tokens=self._usage.cached_prompt_tokens,
                total_tokens=self._usage.total_tokens,
            )

    @staticmethod
    def _extract_message(response: Any) -> tuple[str, str]:
        choices = _value(response, "choices", [])
        if not choices:
            raise DeepSeekResponseError("DeepSeek response contained no choices.")
        message = _value(choices[0], "message", None)
        if message is None:
            raise DeepSeekResponseError("DeepSeek response contained no message.")
        content = _content_to_text(_value(message, "content", ""))
        if not content.strip():
            # OpenAI-compatible gateways occasionally expose the final answer under a sibling
            # field instead of ``content``.  These are answer channels, unlike reasoning fields.
            for field_name in ("output_text", "final", "text"):
                alternative = _content_to_text(_value(message, field_name, ""))
                if alternative.strip():
                    content = alternative
                    break
        reasoning_value = _value(message, "reasoning_content", None)
        if reasoning_value is None:
            reasoning_value = _value(message, "reasoning", "")
        reasoning = _content_to_text(reasoning_value)
        return content, reasoning

    def _record_response(
        self,
        response: Any,
        *,
        operation: str,
        api_requests: int,
        started: float,
        content: str,
        answer_text: str,
        answer_source: str,
        reasoning: str,
        json_mode_used: str | None,
        response_format_fallback: bool,
        contract_validated: bool,
    ) -> None:
        usage = _value(response, "usage", None)
        prompt_tokens = _integer(_value(usage, "prompt_tokens", 0))
        completion_tokens = _integer(_value(usage, "completion_tokens", 0))
        direct_reasoning = _integer(_value(usage, "reasoning_tokens", 0))
        completion_details = _value(usage, "completion_tokens_details", None)
        reasoning_tokens = max(
            direct_reasoning,
            _integer(_value(completion_details, "reasoning_tokens", 0)),
        )
        prompt_details = _value(usage, "prompt_tokens_details", None)
        cached_prompt_tokens = max(
            _integer(_value(usage, "prompt_cache_hit_tokens", 0)),
            _integer(_value(prompt_details, "cached_tokens", 0)),
        )
        total_tokens = _integer(_value(usage, "total_tokens", 0))
        if total_tokens <= 0:
            total_tokens = prompt_tokens + completion_tokens

        choices = _value(response, "choices", [])
        finish_reason = _value(choices[0], "finish_reason", None) if choices else None
        response_id = _value(response, "id", None)
        response_digest = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
        reasoning_digest = (
            hashlib.sha256(reasoning.encode("utf-8")).hexdigest() if reasoning else None
        )
        if reasoning:
            LOG.debug(
                "%s reasoning metadata: chars=%d sha256=%s",
                self.provider_label,
                len(reasoning),
                reasoning_digest,
            )
            if self.reasoning_callback is not None:
                try:
                    self.reasoning_callback(reasoning)
                except Exception:
                    LOG.exception("%s reasoning callback failed; response remains usable.", self.provider_label)

        (
            reasoning_effort_used,
            max_tokens_used,
            timeout_seconds_used,
            request_policy,
        ) = resolve_request_policy(
            default_reasoning_effort=self.reasoning_effort,
            default_max_tokens=self.max_tokens,
            default_timeout_seconds=self.timeout_seconds,
        )
        record = DeepSeekCallRecord(
            operation=operation,
            model=self.model,
            api_requests=api_requests,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            total_tokens=total_tokens,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            response_id=str(response_id) if response_id is not None else None,
            response_digest=response_digest,
            thread_id=threading.get_ident(),
            context_id=current_llm_call_context(),
            answer_source=answer_source,
            content_chars=len(content),
            empty_content=not bool(content.strip()),
            token_exhausted=_is_token_exhaustion_finish(finish_reason),
            reasoning_chars=len(reasoning),
            reasoning_digest=reasoning_digest,
            json_mode_used=json_mode_used,
            response_format_fallback=response_format_fallback,
            contract_validated=contract_validated,
            request_policy=request_policy,
            reasoning_effort_used=reasoning_effort_used,
            max_tokens_used=max_tokens_used,
            timeout_seconds_used=timeout_seconds_used,
        )
        with self._state_lock:
            self._usage = LLMUsageSnapshot(
                api_requests=self._usage.api_requests,
                prompt_tokens=self._usage.prompt_tokens + prompt_tokens,
                completion_tokens=self._usage.completion_tokens + completion_tokens,
                reasoning_tokens=self._usage.reasoning_tokens + reasoning_tokens,
                cached_prompt_tokens=(
                    self._usage.cached_prompt_tokens + cached_prompt_tokens
                ),
                total_tokens=self._usage.total_tokens + total_tokens,
            )
            self._call_records.append(record)

        LOG.info(
            "DeepSeek call: operation=%s model=%s prompt_tokens=%d "
            "completion_tokens=%d reasoning_tokens=%d cached_prompt_tokens=%d",
            operation,
            self.model,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            cached_prompt_tokens,
        )


def _value(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _integer(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _validate_json_response(text: str, schema: type[T]) -> T:
    cleaned = _strip_markdown_fence(_remove_thinking_blocks(text).strip())
    failures: list[Exception] = []
    try:
        payload = json.loads(cleaned)
        if not isinstance(payload, dict):
            raise TypeError("Structured response must be a JSON object.")
        return schema.model_validate(payload)
    except (json.JSONDecodeError, TypeError, ValidationError) as exc:
        failures.append(exc)

    # Reasoning traces can contain illustrative objects before the actual answer.  Scan balanced
    # objects in one pass and accept only a schema-valid candidate; never stringify the whole SDK
    # message or feed arbitrary scratchpad prose into agent logic.
    for candidate in _balanced_json_objects(cleaned):
        try:
            payload = json.loads(candidate)
            if not isinstance(payload, dict):
                continue
            return schema.model_validate(payload)
        except (json.JSONDecodeError, TypeError, ValidationError) as exc:
            failures.append(exc)
    if failures:
        raise failures[-1]
    raise json.JSONDecodeError("No JSON object found", cleaned, 0)


def _validate_truncated_batch_response(text: str, schema: type[T]) -> T:
    """Recover complete list members from a token-truncated outer JSON object.

    Recovery is deliberately narrow: the requested schema must contain exactly one field, that
    field must be a list of Pydantic models, and every retained member must independently pass
    strict item validation.  This prevents prose or incomplete objects from entering agent logic.
    """

    fields = schema.model_fields
    if len(fields) != 1:
        raise TypeError("Truncated recovery requires a single-field batch schema.")
    field_name, field = next(iter(fields.items()))
    annotation = field.annotation
    if get_origin(annotation) is not list:
        raise TypeError("Truncated recovery requires a list field.")
    arguments = get_args(annotation)
    if len(arguments) != 1:
        raise TypeError("Truncated recovery requires a typed list field.")
    item_model = arguments[0]
    if not isinstance(item_model, type) or not issubclass(item_model, BaseModel):
        raise TypeError("Truncated recovery requires Pydantic list members.")

    cleaned = _strip_markdown_fence(_remove_thinking_blocks(text).strip())
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in _nested_balanced_json_objects(cleaned):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or field_name in payload:
            continue
        try:
            validated_item = item_model.model_validate(payload)
        except ValidationError:
            continue
        dumped = validated_item.model_dump(mode="json")
        digest = json.dumps(dumped, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if digest in seen:
            continue
        seen.add(digest)
        items.append(dumped)

    if not items:
        raise json.JSONDecodeError("No complete schema-valid batch members found", cleaned, 0)
    return schema.model_validate({field_name: items})


def _nested_balanced_json_objects(raw: str) -> Iterator[str]:
    starts: list[int] = []
    in_string = False
    escaped = False
    for index, char in enumerate(raw):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            starts.append(index)
        elif char == "}" and starts:
            start = starts.pop()
            yield raw[start : index + 1]


def _finish_reason(response: Any) -> str | None:
    choices = _value(response, "choices", [])
    if not choices:
        return None
    value = _value(choices[0], "finish_reason", None)
    return str(value) if value is not None else None


def _is_token_exhaustion_finish(finish_reason: Any) -> bool:
    normalized = str(finish_reason or "").strip().lower()
    return normalized in {
        "length",
        "max_tokens",
        "max_completion_tokens",
        "token_limit",
    }


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = _value(item, "text", None)
            if text is not None:
                parts.append(str(text))
        return "".join(parts)
    return str(content)


def _looks_like_response_format_error(exc: Exception) -> bool:
    cause = exc.__cause__ or exc
    status_code = _value(cause, "status_code", None)
    message = str(cause).lower()
    return (
        status_code == 400
        and ("response_format" in message or "json_object" in message)
    )


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = _remove_thinking_blocks(raw).strip()
    cleaned = _strip_markdown_fence(cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        candidate = _first_balanced_json_object(cleaned)
        parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise TypeError("Structured response must be a JSON object.")
    return parsed


def _remove_thinking_blocks(raw: str) -> str:
    without_closed = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in without_closed.lower():
        first_object = without_closed.find("{")
        if first_object >= 0:
            return without_closed[first_object:]
    return without_closed


def _strip_markdown_fence(raw: str) -> str:
    stripped = raw.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines:
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _first_balanced_json_object(raw: str) -> str:
    start = raw.find("{")
    if start < 0:
        raise json.JSONDecodeError("No JSON object found", raw, 0)
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return raw[start : index + 1]
    raise json.JSONDecodeError("Unterminated JSON object", raw, start)


def _balanced_json_objects(raw: str) -> Iterator[str]:
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(raw):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield raw[start : index + 1]
                start = None
