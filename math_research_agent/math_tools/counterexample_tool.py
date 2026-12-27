from __future__ import annotations

import re
from typing import Any

import sympy as sp

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    VerificationLevel,
)
from math_research_agent.research.claim_parser import (
    ClaimKind,
    ClaimParser,
    ParsedClaim,
    parse_polynomial_expression,
)


def find_counterexample(
    claim: str,
    hypothesis_id: str,
    minimum: int = -100,
    maximum: int = 100,
    parsed_claim: ParsedClaim | None = None,
) -> ExperimentResult:
    if minimum > maximum:
        raise ValueError("minimum must be less than or equal to maximum.")

    parsed = parsed_claim or ClaimParser().parse(claim)
    if parsed.kind == ClaimKind.DIVISIBILITY:
        return _search_divisibility(parsed, claim, hypothesis_id, minimum, maximum)
    if parsed.kind == ClaimKind.PRIMALITY_UNIVERSAL:
        return _search_primality_universal(parsed, claim, hypothesis_id, minimum, maximum)

    return ExperimentResult(
        id=f"E-{hypothesis_id}-counterexample-search",
        hypothesis_id=hypothesis_id,
        tool_name="counterexample_search",
        status=ExperimentStatus.UNSUPPORTED,
        verification_level=VerificationLevel.UNCHECKED,
        input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
        output_data={"parsed_claim": parsed.model_dump(mode="json")},
        notes="Unsupported counterexample search pattern.",
    )


def validate_counterexample(parsed_claim: ParsedClaim, candidate: dict[str, Any]) -> bool:
    if not parsed_claim.variables:
        return False
    variable = parsed_claim.variables[0]
    raw_value = candidate.get(variable)
    if not isinstance(raw_value, int):
        return False

    if parsed_claim.kind == ClaimKind.DIVISIBILITY:
        if (
            parsed_claim.modulus is None
            or parsed_claim.modulus == 0
            or parsed_claim.expression is None
        ):
            return False
        try:
            expression = parse_polynomial_expression(
                parsed_claim.expression,
                allowed_variables={variable},
            )
        except ValueError:
            return False
        value = int(expression.subs(sp.Symbol(variable), raw_value))
        return value % abs(parsed_claim.modulus) != 0

    if parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
        return _satisfies_premise(parsed_claim, raw_value) and not _satisfies_conclusion(
            parsed_claim,
            raw_value,
        )

    return False


def is_trusted_counterexample(
    parsed_claim: ParsedClaim | None,
    experiment: ExperimentResult,
) -> bool:
    return (
        parsed_claim is not None
        and experiment.status == ExperimentStatus.COUNTEREXAMPLE_FOUND
        and experiment.counterexample is not None
        and experiment.output_data.get("counterexample_validated") is True
        and validate_counterexample(parsed_claim, experiment.counterexample)
    )


def is_trusted_candidate_counterexample(experiment: ExperimentResult) -> bool:
    """Trust a synthesis counterexample only after its typed adapter validates it."""

    return (
        experiment.status == ExperimentStatus.COUNTEREXAMPLE_FOUND
        and experiment.counterexample is not None
        and experiment.output_data.get("candidate_counterexample_validated") is True
    )


def is_any_trusted_counterexample(
    parsed_claim: ParsedClaim | None,
    experiment: ExperimentResult,
) -> bool:
    """One authority for counterexample trust across state, arena, verifier, critic, and report."""

    return is_trusted_counterexample(
        parsed_claim, experiment
    ) or is_trusted_candidate_counterexample(experiment)


def _search_divisibility(
    parsed: ParsedClaim,
    claim: str,
    hypothesis_id: str,
    minimum: int,
    maximum: int,
) -> ExperimentResult:
    if parsed.modulus is None or parsed.expression is None or not parsed.variables:
        return _unsupported_result(parsed, claim, hypothesis_id, minimum, maximum)
    if parsed.modulus == 0:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-counterexample-search",
            hypothesis_id=hypothesis_id,
            tool_name="counterexample_search",
            status=ExperimentStatus.ERROR,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            error="Divisibility by zero is undefined.",
            notes="Divisibility by zero is undefined.",
        )

    variable = parsed.variables[0]
    try:
        expression = parse_polynomial_expression(parsed.expression, allowed_variables={variable})
    except ValueError:
        return _unsupported_result(parsed, claim, hypothesis_id, minimum, maximum)
    symbol = sp.Symbol(variable)
    tested_count = 0
    modulus = abs(parsed.modulus)
    for n in generate_integer_candidates(minimum, maximum, parsed):
        tested_count += 1
        value = int(expression.subs(symbol, n))
        remainder = value % modulus
        if remainder != 0:
            candidate = {
                variable: n,
                "value": value,
                f"remainder_mod_{modulus}": remainder,
            }
            return _counterexample_result(
                parsed,
                claim,
                hypothesis_id,
                minimum,
                maximum,
                candidate,
                tested_count,
            )

    return _passed_result(
        parsed,
        claim,
        hypothesis_id,
        minimum,
        maximum,
        tested_count,
        "No counterexample was found in the bounded integer range.",
    )


def _search_primality_universal(
    parsed: ParsedClaim,
    claim: str,
    hypothesis_id: str,
    minimum: int,
    maximum: int,
) -> ExperimentResult:
    if not parsed.variables:
        return _unsupported_result(parsed, claim, hypothesis_id, minimum, maximum)

    candidates = generate_integer_candidates(minimum, maximum, parsed)

    variable = parsed.variables[0]
    tested_count = 0
    for n in candidates:
        if not _satisfies_premise(parsed, n):
            continue
        tested_count += 1
        if not _satisfies_conclusion(parsed, n):
            candidate = _candidate_output(parsed, variable, n)
            return _counterexample_result(
                parsed,
                claim,
                hypothesis_id,
                minimum,
                maximum,
                candidate,
                tested_count,
            )

    return _passed_result(
        parsed,
        claim,
        hypothesis_id,
        minimum,
        maximum,
        tested_count,
        "No premise-satisfying counterexample was found in the bounded range.",
    )


def _satisfies_premise(parsed: ParsedClaim, n: int) -> bool:
    return _satisfies_predicate(parsed.premise, n)


def _satisfies_conclusion(parsed: ParsedClaim, n: int) -> bool:
    value = n
    if parsed.expression is not None:
        variable = parsed.variables[0]
        expression = parse_polynomial_expression(
            parsed.expression,
            allowed_variables={variable},
        )
        value = int(expression.subs(sp.Symbol(variable), n))
    return _satisfies_predicate(parsed.conclusion, value)


def _satisfies_predicate(predicate: str | None, value: int) -> bool:
    if predicate == "integer":
        return True
    if predicate == "odd":
        return value > 1 and value % 2 != 0
    if predicate == "even":
        return value > 1 and value % 2 == 0
    if predicate == "prime":
        return bool(sp.isprime(value))
    if predicate == "composite":
        return value > 1 and not sp.isprime(value)
    if predicate == "positive":
        return value > 0
    if predicate == "negative":
        return value < 0
    if predicate == "nonzero":
        return value != 0
    return False


def _candidate_output(parsed: ParsedClaim, variable: str, n: int) -> dict[str, Any]:
    output: dict[str, Any] = {
        variable: n,
        "premise": parsed.premise,
        "conclusion": parsed.conclusion,
        "premise_satisfied": True,
        "conclusion_satisfied": False,
    }
    if parsed.expression is not None:
        expression = parse_polynomial_expression(parsed.expression, allowed_variables={variable})
        value = int(expression.subs(sp.Symbol(variable), n))
        output["value"] = value
        output["factorization"] = str(sp.factorint(value)) if value > 1 else "{}"
    output["n_is_odd"] = n % 2 != 0
    output["n_is_even"] = n % 2 == 0
    if parsed.premise == "prime" or parsed.conclusion == "prime":
        output["n_is_prime"] = bool(sp.isprime(n))
    if parsed.premise == "composite" or parsed.conclusion == "composite":
        output["n_is_composite"] = n > 1 and not sp.isprime(n)
    if parsed.expression is not None:
        value = int(output["value"])
        output["value_is_prime"] = bool(sp.isprime(value))
        output["value_is_composite"] = value > 1 and not sp.isprime(value)
    return output


def generate_integer_candidates(
    minimum: int,
    maximum: int,
    parsed_claim: ParsedClaim,
) -> list[int]:
    constants = _integer_constants(parsed_claim)
    priority = [0, 1, -1, 2, -2]
    for constant in constants:
        priority.extend([constant, -constant])

    ordered: list[int] = []
    seen: set[int] = set()
    for candidate in priority:
        if minimum <= candidate <= maximum and candidate not in seen:
            ordered.append(candidate)
            seen.add(candidate)

    remaining = [
        candidate
        for candidate in range(minimum, maximum + 1)
        if candidate not in seen
    ]
    remaining.sort(key=lambda value: (abs(value), value < 0, value))
    return ordered + remaining


def _integer_constants(parsed_claim: ParsedClaim) -> list[int]:
    text_parts = [
        parsed_claim.expression or "",
        parsed_claim.lhs or "",
        parsed_claim.rhs or "",
    ]
    constants: set[int] = set()
    for text in text_parts:
        for match in re.findall(r"(?<![a-zA-Z_])-?\d+", text):
            constants.add(abs(int(match)))
    return sorted(constants)


def _counterexample_result(
    parsed: ParsedClaim,
    claim: str,
    hypothesis_id: str,
    minimum: int,
    maximum: int,
    counterexample: dict[str, Any],
    tested_count: int,
) -> ExperimentResult:
    is_valid = validate_counterexample(parsed, counterexample)
    if not is_valid:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-counterexample-search",
            hypothesis_id=hypothesis_id,
            tool_name="counterexample_search",
            status=ExperimentStatus.FAILED,
            score_delta=-0.50,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
            output_data={
                "tested_count": tested_count,
                "counterexample_found": True,
                "counterexample_validated": False,
                "parsed_claim": parsed.model_dump(mode="json"),
            },
            counterexample=counterexample,
            notes="Rejected invalid counterexample candidate.",
        )

    return ExperimentResult(
        id=f"E-{hypothesis_id}-counterexample-search",
        hypothesis_id=hypothesis_id,
        tool_name="counterexample_search",
        status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
        score_delta=-1.0,
        verification_level=VerificationLevel.SAMPLED_TESTS,
        input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
        output_data={
            "tested_count": tested_count,
            "counterexample_found": True,
            "counterexample_validated": True,
            "parsed_claim": parsed.model_dump(mode="json"),
        },
        counterexample=counterexample,
        notes="A validated counterexample refutes the universal claim.",
    )


def _passed_result(
    parsed: ParsedClaim,
    claim: str,
    hypothesis_id: str,
    minimum: int,
    maximum: int,
    tested_count: int,
    notes: str,
) -> ExperimentResult:
    return ExperimentResult(
        id=f"E-{hypothesis_id}-counterexample-search",
        hypothesis_id=hypothesis_id,
        tool_name="counterexample_search",
        status=ExperimentStatus.PASSED,
        score_delta=0.25,
        verification_level=VerificationLevel.SAMPLED_TESTS,
        input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
        output_data={
            "tested_count": tested_count,
            "counterexample_found": False,
            "parsed_claim": parsed.model_dump(mode="json"),
        },
        notes=notes,
    )


def _unsupported_result(
    parsed: ParsedClaim,
    claim: str,
    hypothesis_id: str,
    minimum: int,
    maximum: int,
) -> ExperimentResult:
    return ExperimentResult(
        id=f"E-{hypothesis_id}-counterexample-search",
        hypothesis_id=hypothesis_id,
        tool_name="counterexample_search",
        status=ExperimentStatus.UNSUPPORTED,
        verification_level=VerificationLevel.UNCHECKED,
        input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
        output_data={"parsed_claim": parsed.model_dump(mode="json")},
        notes="Parsed claim is not sufficient for counterexample search.",
    )
