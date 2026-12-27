from __future__ import annotations

from math_research_agent.core.schemas import ExperimentStatus
from math_research_agent.math_tools.brute_force_tool import bounded_integer_divisibility_check
from math_research_agent.math_tools.counterexample_tool import (
    find_counterexample,
    generate_integer_candidates,
    is_trusted_counterexample,
    validate_counterexample,
)
from math_research_agent.research.claim_parser import ClaimParser


def test_no_counterexample_for_n_cubed_minus_n_in_bounded_range() -> None:
    result = find_counterexample(
        "n^3 - n is divisible by 6 for every integer n",
        hypothesis_id="H1",
        minimum=-20,
        maximum=20,
    )

    assert result.status == ExperimentStatus.PASSED
    assert result.counterexample is None
    assert result.output_data["counterexample_found"] is False


def test_counterexample_for_all_odd_numbers_are_prime() -> None:
    result = find_counterexample(
        "all odd numbers are prime",
        hypothesis_id="H1",
        minimum=3,
        maximum=15,
    )

    assert result.status == ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert result.counterexample is not None
    assert result.counterexample["n"] == 9
    assert result.counterexample["n_is_odd"] is True
    assert result.counterexample["conclusion_satisfied"] is False


def test_counterexample_for_euler_prime_polynomial_prefers_n_41() -> None:
    result = find_counterexample(
        "n^2 + n + 41 is prime for all n",
        hypothesis_id="H1",
        minimum=0,
        maximum=100,
    )

    assert result.status == ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert result.counterexample is not None
    assert result.counterexample["n"] == 41
    assert result.counterexample["value"] == 41 * 43
    assert result.counterexample["value_is_prime"] is False
    assert result.counterexample["value_is_composite"] is True
    assert "41" in result.counterexample["factorization"]
    assert "43" in result.counterexample["factorization"]


def test_unsupported_counterexample_pattern_is_not_error() -> None:
    result = find_counterexample(
        "triangles are elegant",
        hypothesis_id="H1",
        minimum=-5,
        maximum=5,
    )

    assert result.status == ExperimentStatus.UNSUPPORTED
    assert result.error is None


def test_counterexample_for_all_primes_are_odd_is_two() -> None:
    result = find_counterexample(
        "all primes are odd",
        hypothesis_id="H1",
        minimum=-20,
        maximum=20,
    )

    assert result.status == ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert result.counterexample is not None
    assert result.counterexample["n"] == 2
    assert result.counterexample["premise"] == "prime"
    assert result.counterexample["conclusion"] == "odd"
    assert result.counterexample["premise_satisfied"] is True
    assert result.counterexample["conclusion_satisfied"] is False


def test_nine_is_invalid_counterexample_to_all_primes_are_odd() -> None:
    parsed = ClaimParser().parse("all primes are odd")

    assert validate_counterexample(parsed, {"n": 9}) is False


def test_two_is_valid_counterexample_to_all_primes_are_odd() -> None:
    parsed = ClaimParser().parse("all primes are odd")

    assert validate_counterexample(parsed, {"n": 2}) is True


def test_counterexample_for_all_even_integers_are_composite_is_two() -> None:
    result = find_counterexample(
        "all even integers are composite",
        hypothesis_id="H1",
        minimum=-20,
        maximum=20,
    )

    assert result.status == ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert result.counterexample is not None
    assert result.counterexample["n"] == 2
    assert result.counterexample["premise"] == "even"
    assert result.counterexample["conclusion"] == "composite"
    assert result.counterexample["premise_satisfied"] is True
    assert result.counterexample["conclusion_satisfied"] is False


def test_general_candidate_order_uses_small_values_and_expression_constants() -> None:
    parsed = ClaimParser().parse("n^2 + n + 41 is prime for all n")
    candidates = generate_integer_candidates(-50, 50, parsed)

    assert candidates[:5] == [0, 1, -1, 2, -2]
    assert 41 in candidates[:10]
    assert candidates.index(41) < candidates.index(9)


def test_modulus_zero_returns_controlled_tool_errors() -> None:
    claim = "n^2 + n is divisible by 0 for every integer n"

    bounded = bounded_integer_divisibility_check(claim, hypothesis_id="H1")
    counterexample = find_counterexample(claim, hypothesis_id="H1")

    assert bounded.status == ExperimentStatus.ERROR
    assert bounded.error == "Divisibility by zero is undefined."
    assert counterexample.status == ExperimentStatus.ERROR
    assert counterexample.error == "Divisibility by zero is undefined."


def test_trusted_counterexample_requires_validation_flag() -> None:
    parsed = ClaimParser().parse("all primes are odd")
    result = find_counterexample(
        "all primes are odd",
        hypothesis_id="H1",
        minimum=-20,
        maximum=20,
    )

    assert is_trusted_counterexample(parsed, result) is True
    untrusted = result.model_copy(update={"output_data": {"counterexample_validated": False}})
    assert is_trusted_counterexample(parsed, untrusted) is False
