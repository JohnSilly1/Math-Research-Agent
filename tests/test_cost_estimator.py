from __future__ import annotations

import pytest

from math_research_agent.benchmark.cost import estimate_cost


def test_cost_estimator_does_not_double_count_reasoning_tokens() -> None:
    estimate = estimate_cost(
        prompt_tokens=1_000_000,
        cached_prompt_tokens=250_000,
        completion_tokens=500_000,
        input_per_million=2.0,
        cached_input_per_million=0.5,
        output_per_million=4.0,
    )

    assert estimate["input_cost"] == 1.5
    assert estimate["cached_input_cost"] == 0.125
    assert estimate["output_cost"] == 2.0
    assert estimate["estimated_total_cost"] == 3.625


def test_cost_estimator_rejects_impossible_cache_count() -> None:
    with pytest.raises(ValueError):
        estimate_cost(
            prompt_tokens=10,
            cached_prompt_tokens=11,
            completion_tokens=0,
            input_per_million=1.0,
            output_per_million=1.0,
        )
