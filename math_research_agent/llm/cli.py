from __future__ import annotations

import argparse
import os
from pathlib import Path

from math_research_agent.llm.deepseek_provider import DeepSeekProvider
from math_research_agent.llm.nvidia_nim_provider import NVIDIANIMProvider
from math_research_agent.llm.ollama_provider import OllamaProvider
from math_research_agent.llm.provider import LLMProvider


def add_llm_provider_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("LLM provider")
    group.add_argument(
        "--llm-provider",
        choices=("none", "deepseek", "nvidia-nim", "ollama"),
        default=os.getenv("MRA_LLM_PROVIDER", "none"),
        help="Enable a concrete LLM provider. The deterministic fallback remains available.",
    )
    group.add_argument(
        "--deepseek-model",
        default=os.getenv("DEEPSEEK_MODEL"),
        help=(
            "Exact model id from the configured DeepSeek-compatible endpoint. Required when "
            "--llm-provider=deepseek; no model alias is silently assumed."
        ),
    )
    group.add_argument(
        "--deepseek-base-url",
        default=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )
    group.add_argument(
        "--deepseek-api-key-env",
        default=os.getenv("MRA_DEEPSEEK_API_KEY_ENV", "DEEPSEEK_API_KEY"),
        help="Environment variable holding the API key. The key is never accepted as a CLI value.",
    )
    group.add_argument(
        "--deepseek-api-key-file",
        type=Path,
        help="Optional UTF-8 file containing the API key; safer than command-line literals.",
    )
    group.add_argument(
        "--deepseek-temperature",
        type=_optional_float_value,
        default=_optional_float_value(os.getenv("MRA_DEEPSEEK_TEMPERATURE", "0.3")),
        help="Sampling temperature, or 'none' to omit the parameter for strict reasoning models.",
    )
    group.add_argument(
        "--deepseek-max-tokens",
        type=int,
        default=int(os.getenv("MRA_DEEPSEEK_MAX_TOKENS", "4096")),
    )
    group.add_argument(
        "--deepseek-timeout",
        type=float,
        default=float(os.getenv("MRA_DEEPSEEK_TIMEOUT", "120")),
    )
    group.add_argument(
        "--deepseek-max-retries",
        type=int,
        default=int(os.getenv("MRA_DEEPSEEK_MAX_RETRIES", "2")),
    )
    group.add_argument(
        "--deepseek-max-concurrent",
        type=int,
        default=int(os.getenv("MRA_DEEPSEEK_MAX_CONCURRENT", "3")),
    )
    group.add_argument(
        "--deepseek-max-api-requests",
        type=int,
        default=_optional_int(os.getenv("MRA_DEEPSEEK_MAX_API_REQUESTS")),
        help=("Hard provider-level request cap shared across the benchmark run; "
            "requires --deepseek-max-retries=0."),
    )
    group.add_argument(
        "--deepseek-thinking-mode",
        choices=("model-default", "extra-body"),
        default=os.getenv("MRA_DEEPSEEK_THINKING_MODE", "model-default"),
        help=(
            "model-default sends no vendor-specific parameter. extra-body sends an explicit "
            "thinking object and should be used only when the endpoint documents it."
        ),
    )
    group.add_argument(
        "--deepseek-thinking-budget",
        type=int,
        default=_optional_int(os.getenv("MRA_DEEPSEEK_THINKING_BUDGET")),
    )
    group.add_argument(
        "--deepseek-reasoning-effort",
        choices=("low", "medium", "high", "max"),
        default=os.getenv("MRA_DEEPSEEK_REASONING_EFFORT") or None,
        help=(
            "Optional explicit reasoning-effort passthrough. Omitted by default; use only when "
            "the selected endpoint/model documents low, medium, high, or max."
        ),
    )
    group.add_argument(
        "--deepseek-json-mode",
        choices=("auto", "response-format", "prompt-only"),
        default=os.getenv("MRA_DEEPSEEK_JSON_MODE", "auto"),
    )
    group.add_argument(
        "--deepseek-token-parameter",
        choices=("max_tokens", "max_completion_tokens"),
        default=os.getenv("MRA_DEEPSEEK_TOKEN_PARAMETER", "max_tokens"),
        help="Compatibility switch for OpenAI-compatible endpoints.",
    )
    group.add_argument(
        "--nvidia-model",
        default=os.getenv("NVIDIA_NIM_MODEL"),
        help=(
            "Exact NVIDIA NIM model id. Required with --llm-provider=nvidia-nim; "
            "no catalog alias is assumed."
        ),
    )
    group.add_argument(
        "--nvidia-base-url",
        default=os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    )
    group.add_argument(
        "--nvidia-api-key-env",
        default=os.getenv("MRA_NVIDIA_API_KEY_ENV", "NVIDIA_API_KEY"),
        help="Environment variable holding the NVIDIA API key.",
    )
    group.add_argument(
        "--nvidia-api-key-file",
        type=Path,
        help="Optional UTF-8 file containing the NVIDIA API key.",
    )
    group.add_argument(
        "--nvidia-temperature",
        type=_optional_float_value,
        default=_optional_float_value(os.getenv("MRA_NVIDIA_TEMPERATURE", "0.3")),
    )
    group.add_argument(
        "--nvidia-max-tokens",
        type=int,
        default=int(os.getenv("MRA_NVIDIA_MAX_TOKENS", "4096")),
    )
    group.add_argument(
        "--nvidia-timeout",
        type=float,
        default=float(os.getenv("MRA_NVIDIA_TIMEOUT", "120")),
    )
    group.add_argument(
        "--nvidia-max-retries",
        type=int,
        default=int(os.getenv("MRA_NVIDIA_MAX_RETRIES", "2")),
    )
    group.add_argument(
        "--nvidia-max-concurrent",
        type=int,
        default=int(os.getenv("MRA_NVIDIA_MAX_CONCURRENT", "3")),
    )
    group.add_argument(
        "--nvidia-max-api-requests",
        type=int,
        default=_optional_int(os.getenv("MRA_NVIDIA_MAX_API_REQUESTS")),
        help="Hard NIM request cap; requires --nvidia-max-retries=0.",
    )
    group.add_argument(
        "--nvidia-thinking-mode",
        choices=("model-default", "extra-body"),
        default=os.getenv("MRA_NVIDIA_THINKING_MODE", "model-default"),
        help="Use extra-body only when the selected NIM model documents that payload.",
    )
    group.add_argument(
        "--nvidia-thinking-budget",
        type=int,
        default=_optional_int(os.getenv("MRA_NVIDIA_THINKING_BUDGET")),
    )
    group.add_argument(
        "--nvidia-json-mode",
        choices=("auto", "response-format", "prompt-only"),
        default=os.getenv("MRA_NVIDIA_JSON_MODE", "auto"),
    )
    group.add_argument(
        "--nvidia-token-parameter",
        choices=("max_tokens", "max_completion_tokens"),
        default=os.getenv("MRA_NVIDIA_TOKEN_PARAMETER", "max_tokens"),
    )
    group.add_argument(
        "--ollama-model",
        default=os.getenv("OLLAMA_MODEL", "llama3.1"),
    )
    group.add_argument(
        "--ollama-host",
        default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
    )


def build_llm_provider(args: argparse.Namespace) -> LLMProvider | None:
    provider_name = args.llm_provider
    if provider_name == "none":
        return None
    if provider_name == "ollama":
        return OllamaProvider(
            model=args.ollama_model,
            host=args.ollama_host,
            timeout_seconds=args.deepseek_timeout,
            retries=args.deepseek_max_retries,
        )
    if provider_name == "nvidia-nim":
        model = (args.nvidia_model or "").strip()
        if not model:
            raise ValueError(
                "--nvidia-model or NVIDIA_NIM_MODEL is required. Use the exact model id "
                "shown by your NVIDIA NIM endpoint."
            )
        api_key = _load_api_key(
            args.nvidia_api_key_file, args.nvidia_api_key_env, provider_label="NVIDIA NIM"
        )
        return NVIDIANIMProvider(
            api_key=api_key,
            model=model,
            base_url=args.nvidia_base_url,
            temperature=args.nvidia_temperature,
            max_tokens=args.nvidia_max_tokens,
            timeout_seconds=args.nvidia_timeout,
            max_retries=args.nvidia_max_retries,
            thinking_mode=args.nvidia_thinking_mode,
            thinking_budget_tokens=args.nvidia_thinking_budget,
            json_mode=args.nvidia_json_mode,
            token_parameter=args.nvidia_token_parameter,
            max_concurrent_requests=args.nvidia_max_concurrent,
            max_api_requests=args.nvidia_max_api_requests,
        )
    if provider_name != "deepseek":
        raise ValueError(f"Unsupported LLM provider: {provider_name}")

    model = (args.deepseek_model or "").strip()
    if not model:
        raise ValueError(
            "--deepseek-model or DEEPSEEK_MODEL is required. Use the exact model id exposed "
            "by your current endpoint."
        )
    api_key = _load_api_key(
        args.deepseek_api_key_file, args.deepseek_api_key_env, provider_label="DeepSeek"
    )
    return DeepSeekProvider(
        api_key=api_key,
        model=model,
        base_url=args.deepseek_base_url,
        temperature=args.deepseek_temperature,
        max_tokens=args.deepseek_max_tokens,
        timeout_seconds=args.deepseek_timeout,
        max_retries=args.deepseek_max_retries,
        thinking_mode=args.deepseek_thinking_mode,
        thinking_budget_tokens=args.deepseek_thinking_budget,
        reasoning_effort=args.deepseek_reasoning_effort,
        json_mode=args.deepseek_json_mode,
        token_parameter=args.deepseek_token_parameter,
        max_concurrent_requests=args.deepseek_max_concurrent,
        max_api_requests=args.deepseek_max_api_requests,
    )


def close_llm_provider(provider: LLMProvider | None) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        close()


def _load_api_key(
    path: Path | None, env_name: str, *, provider_label: str = "LLM"
) -> str:
    if path is not None:
        value = path.read_text(encoding="utf-8").strip()
    else:
        value = os.getenv(env_name, "").strip()
    if not value:
        source = str(path) if path is not None else f"environment variable {env_name}"
        raise ValueError(f"{provider_label} API key is missing from {source}.")
    return value


def _optional_int(value: str | None) -> int | None:
    return int(value) if value not in {None, ""} else None


def _optional_float_value(value: str | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float):
        return value
    normalized = value.strip().lower()
    if normalized in {"none", "omit", "null"}:
        return None
    return float(normalized)
