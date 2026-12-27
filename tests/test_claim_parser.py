from __future__ import annotations

import pytest

from math_research_agent.research.claim_parser import (
    ClaimKind,
    ClaimParser,
    parse_polynomial_expression,
)


def test_parser_distinguishes_prime_predicate_direction() -> None:
    parser = ClaimParser()

    odd_implies_prime = parser.parse("all odd numbers are prime")
    prime_implies_odd = parser.parse("all primes are odd")

    assert odd_implies_prime.kind == ClaimKind.PRIMALITY_UNIVERSAL
    assert odd_implies_prime.premise == "odd"
    assert odd_implies_prime.conclusion == "prime"
    assert prime_implies_odd.kind == ClaimKind.PRIMALITY_UNIVERSAL
    assert prime_implies_odd.premise == "prime"
    assert prime_implies_odd.conclusion == "odd"


def test_parser_handles_general_predicate_universal_forms() -> None:
    parser = ClaimParser()

    prime_number = parser.parse("all prime numbers are odd")
    positive_prime = parser.parse("every prime number is positive")
    even_composite = parser.parse("all even integers are composite")

    assert prime_number.kind == ClaimKind.PRIMALITY_UNIVERSAL
    assert prime_number.premise == "prime"
    assert prime_number.conclusion == "odd"
    assert positive_prime.premise == "prime"
    assert positive_prime.conclusion == "positive"
    assert even_composite.premise == "even"
    assert even_composite.conclusion == "composite"


def test_safe_expression_parser_handles_implicit_multiplication() -> None:
    assert str(parse_polynomial_expression("2ab", {"a", "b"})) == "2*a*b"
    assert str(parse_polynomial_expression("n(n-1)", {"n"})) == "n*(n - 1)"
    assert str(parse_polynomial_expression("x^2 + 2x + 1", {"x"})) == "x**2 + 2*x + 1"
    assert str(parse_polynomial_expression("n^3 - n", {"n"})) == "n**3 - n"
    assert str(parse_polynomial_expression("number^2 + number", {"number"})) == (
        "number**2 + number"
    )
    assert str(parse_polynomial_expression("count^2 + count", {"count"})) == (
        "count**2 + count"
    )


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo bad')",
        "sin(x)",
        "x.__class__",
        "open('file')",
    ],
)
def test_safe_expression_parser_rejects_unsafe_strings(expression: str) -> None:
    with pytest.raises(ValueError):
        parse_polynomial_expression(expression, {"x"})


@pytest.mark.parametrize("expression", ["1/(x-1)", "x/(x+1)", "2/(n+1)"])
def test_safe_expression_parser_rejects_rational_non_polynomials(expression: str) -> None:
    variables = {"x"} if "x" in expression else {"n"}
    with pytest.raises(ValueError):
        parse_polynomial_expression(expression, variables)


def test_parser_handles_whitespace_and_multiletter_divisibility_variables() -> None:
    parser = ClaimParser()

    spaced = parser.parse("Prove that n ^ 2 + n is divisible by 2 for every integer n.")
    number = parser.parse(
        "number^2 + number is divisible by 2 for every integer number"
    )
    count = parser.parse("count^2 + count is divisible by 2 for every integer count")

    assert spaced.expression == "n**2 + n"
    assert spaced.modulus == 2
    assert number.variables == ["number"]
    assert number.expression == "number**2 + number"
    assert count.variables == ["count"]
    assert count.expression == "count**2 + count"


def test_parser_accepts_divisibility_by_zero_as_parseable_claim() -> None:
    parsed = ClaimParser().parse(
        "n^2 + n is divisible by 0 for every integer n"
    )

    assert parsed.kind == ClaimKind.DIVISIBILITY
    assert parsed.modulus == 0


@pytest.mark.parametrize(
    "text",
    [
        "Prove that n^3 - n is divisible by 6 for every integer n.",
        "For all integers n, n^3 - n is divisible by 6.",
        "For every integer n: n³ − n is divisible by 6.",
        "6 divides n^3 - n for all integers n.",
    ],
)
def test_parser_accepts_common_divisibility_wordings(text: str) -> None:
    parsed = ClaimParser().parse(text)
    assert parsed.kind == ClaimKind.DIVISIBILITY
    assert parsed.variables == ["n"]
    assert parsed.expression == "n**3 - n"
    assert parsed.modulus == 6
