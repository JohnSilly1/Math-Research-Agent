from __future__ import annotations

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


def bounded_integer_divisibility_check(
    claim: str,
    hypothesis_id: str,
    minimum: int = -100,
    maximum: int = 100,
    parsed_claim: ParsedClaim | None = None,
) -> ExperimentResult:
    if minimum > maximum:
        raise ValueError("minimum must be less than or equal to maximum.")

    parsed = parsed_claim or ClaimParser().parse(claim)
    if parsed.kind != ClaimKind.DIVISIBILITY or parsed.modulus is None or not parsed.variables:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-bounded-integer-divisibility",
            hypothesis_id=hypothesis_id,
            tool_name="bounded_integer_divisibility",
            status=ExperimentStatus.UNSUPPORTED,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
            notes="Unsupported bounded integer divisibility pattern.",
        )
    if parsed.modulus == 0:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-bounded-integer-divisibility",
            hypothesis_id=hypothesis_id,
            tool_name="bounded_integer_divisibility",
            status=ExperimentStatus.ERROR,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            error="Divisibility by zero is undefined.",
            notes="Divisibility by zero is undefined.",
        )

    variable = parsed.variables[0]
    try:
        expression = parse_polynomial_expression(
            parsed.expression or "",
            allowed_variables={variable},
        )
    except ValueError as exc:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-bounded-integer-divisibility",
            hypothesis_id=hypothesis_id,
            tool_name="bounded_integer_divisibility",
            status=ExperimentStatus.UNSUPPORTED,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            notes=f"Unsupported bounded integer divisibility pattern: {exc}",
        )
    symbol = sp.Symbol(variable)
    modulus = abs(parsed.modulus)
    for n in range(minimum, maximum + 1):
        value = int(expression.subs(symbol, n))
        remainder = value % modulus
        if remainder != 0:
            counterexample: dict[str, Any] = {
                variable: n,
                "value": value,
                f"remainder_mod_{modulus}": remainder,
            }
            return ExperimentResult(
                id=f"E-{hypothesis_id}-bounded-integer-divisibility",
                hypothesis_id=hypothesis_id,
                tool_name="bounded_integer_divisibility",
                status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
                score_delta=-1.0,
                verification_level=VerificationLevel.SAMPLED_TESTS,
                input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
                output_data={
                    "tested_count": n - minimum + 1,
                    "parsed_claim": parsed.model_dump(mode="json"),
                    "counterexample_validated": True,
                },
                counterexample=counterexample,
                notes="A valid counterexample refutes the tested universal claim.",
            )

    return ExperimentResult(
        id=f"E-{hypothesis_id}-bounded-integer-divisibility",
        hypothesis_id=hypothesis_id,
        tool_name="bounded_integer_divisibility",
        status=ExperimentStatus.PASSED,
        score_delta=0.35,
        verification_level=VerificationLevel.SAMPLED_TESTS,
        input_data={"claim": claim, "minimum": minimum, "maximum": maximum},
        output_data={
            "tested_count": maximum - minimum + 1,
            "counterexample_found": False,
            "parsed_claim": parsed.model_dump(mode="json"),
        },
        notes="Bounded integer tests support the claim but do not prove it for all integers.",
    )
