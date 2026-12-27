from __future__ import annotations

import re
from collections.abc import Mapping

from math_research_agent.core.schemas import Hypothesis

FLOOR_SUM_ADAPTER = "floor_sum_n_plus_one"
PERMUTATION_MINIMUM_ADAPTER = "permutation_floor_assignment"
CYCLIC_FUNCTIONAL_EQUATION_ADAPTER = "cyclic_cubic_functional_equation"
GENERIC_UNIVARIATE_POLYNOMIAL_ADAPTER = "generic_univariate_polynomial_system"
KNOWN_SYNTHESIS_ADAPTERS = {
    FLOOR_SUM_ADAPTER,
    PERMUTATION_MINIMUM_ADAPTER,
    CYCLIC_FUNCTIONAL_EQUATION_ADAPTER,
    GENERIC_UNIVARIATE_POLYNOMIAL_ADAPTER,
}


def synthesis_adapter_from_source(original_problem: str) -> str | None:
    """Select an executable synthesis adapter from immutable source text only."""

    text = original_problem.lower()
    compact = re.sub(r"\s+", "", text.replace("\\", ""))
    if "quotient" in text and "n+1" in compact and "n^3" in compact:
        return FLOOR_SUM_ADAPTER
    if (
        ("bijection" in text or "permutation" in text)
        and "floor" in text
        and "pi(i)" in compact
    ):
        return PERMUTATION_MINIMUM_ADAPTER
    if "4g" in compact and "x^{2}y+y^{2}z+z^{2}x" in compact:
        return CYCLIC_FUNCTIONAL_EQUATION_ADAPTER
    return None


def synthesis_adapter_for_hypothesis(hypothesis: Hypothesis) -> str | None:
    derived = synthesis_adapter_from_source(
        str(hypothesis.metadata.get("original_problem", ""))
    )
    if derived is not None:
        return derived

    # Only the in-process deterministic synthesizer may declare an adapter when the source
    # recognizer has no match. LLM-provided structured_data is never executable policy.
    source = str(hypothesis.metadata.get("source", ""))
    structured = hypothesis.metadata.get("structured_candidate")
    if source.startswith("deterministic_") and isinstance(structured, Mapping):
        declared = structured.get("adapter")
        if isinstance(declared, str) and declared in KNOWN_SYNTHESIS_ADAPTERS:
            return declared
    return None
