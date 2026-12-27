from __future__ import annotations

import sympy as sp
import pytest

from math_research_agent.conjectures.generator import ConjectureGenerator, GeneratorConfig
from math_research_agent.conjectures.schemas import ConjectureKind

pytestmark = pytest.mark.unit


def test_exact_identity_is_rechecked_symbolically() -> None:
    x = sp.Symbol("x")
    generator = ConjectureGenerator(GeneratorConfig(max_candidates=10), variable=x)
    candidates = generator.discover_from_expressions(
        [x * (x + 1), x**2 + x, (x + 1) ** 2 - (2 * x + 1)]
    )

    assert candidates
    assert all(candidate.kind == ConjectureKind.EXACT_IDENTITY for candidate in candidates)
    assert all(candidate.exact_symbolic_check for candidate in candidates)
    assert all(candidate.normalized_difference == "0" for candidate in candidates)


def test_generator_is_reproducible_and_operation_bounded() -> None:
    config = GeneratorConfig(seed=7, max_depth=3, max_operations=12)
    first = ConjectureGenerator(config).generate_expressions(20)
    second = ConjectureGenerator(config).generate_expressions(20)

    assert [sp.srepr(expr) for expr in first] == [sp.srepr(expr) for expr in second]
    assert all(int(sp.count_ops(expr)) <= 12 for expr in first)


def test_invalid_numeric_precision_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        GeneratorConfig(numeric_precision=30, numeric_tolerance_digits=30)
