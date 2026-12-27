from __future__ import annotations

import argparse
import json
from pathlib import Path


def estimate_cost(
    *,
    prompt_tokens: int,
    cached_prompt_tokens: int,
    completion_tokens: int,
    input_per_million: float,
    output_per_million: float,
    cached_input_per_million: float | None = None,
) -> dict[str, float | int]:
    if min(prompt_tokens, cached_prompt_tokens, completion_tokens) < 0:
        raise ValueError("token counts must be non-negative")
    if cached_prompt_tokens > prompt_tokens:
        raise ValueError("cached_prompt_tokens cannot exceed prompt_tokens")
    if input_per_million < 0 or output_per_million < 0:
        raise ValueError("prices must be non-negative")
    cached_rate = (
        input_per_million
        if cached_input_per_million is None
        else cached_input_per_million
    )
    if cached_rate < 0:
        raise ValueError("cached input price must be non-negative")

    uncached_prompt_tokens = prompt_tokens - cached_prompt_tokens
    input_cost = uncached_prompt_tokens * input_per_million / 1_000_000
    cached_input_cost = cached_prompt_tokens * cached_rate / 1_000_000
    output_cost = completion_tokens * output_per_million / 1_000_000
    return {
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_prompt_tokens,
        "uncached_prompt_tokens": uncached_prompt_tokens,
        "completion_tokens": completion_tokens,
        "input_cost": input_cost,
        "cached_input_cost": cached_input_cost,
        "output_cost": output_cost,
        "estimated_total_cost": input_cost + cached_input_cost + output_cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate benchmark LLM cost using caller-supplied current prices. "
            "Reasoning tokens are not added twice because providers usually include them "
            "inside completion_tokens."
        )
    )
    parser.add_argument("report", type=Path)
    parser.add_argument("--input-per-million", type=float, required=True)
    parser.add_argument("--output-per-million", type=float, required=True)
    parser.add_argument("--cached-input-per-million", type=float)
    parser.add_argument("--json", type=Path, help="Optional output JSON path.")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    cases = report.get("cases", [])
    prompt_tokens = sum(int(case.get("llm_prompt_tokens", 0)) for case in cases)
    cached_tokens = sum(
        int(case.get("llm_cached_prompt_tokens", 0)) for case in cases
    )
    completion_tokens = sum(
        int(case.get("llm_completion_tokens", 0)) for case in cases
    )
    estimate = estimate_cost(
        prompt_tokens=prompt_tokens,
        cached_prompt_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        input_per_million=args.input_per_million,
        output_per_million=args.output_per_million,
        cached_input_per_million=args.cached_input_per_million,
    )
    rendered = json.dumps(estimate, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
