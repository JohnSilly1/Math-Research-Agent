from __future__ import annotations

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


def simplify_expression(expression: sp.Expr) -> sp.Expr:
    return sp.simplify(expression)


def factor_expression(expression: sp.Expr) -> sp.Expr:
    return sp.factor(expression)


def expand_expression(expression: sp.Expr) -> sp.Expr:
    return sp.expand(expression)


def factor_known_integer_expression(
    claim: str,
    hypothesis_id: str,
    parsed_claim: ParsedClaim | None = None,
    max_symbolic_modulus: int = 500,
) -> ExperimentResult:
    parsed = parsed_claim or ClaimParser().parse(claim)
    if parsed.kind != ClaimKind.DIVISIBILITY or not parsed.variables or parsed.modulus is None:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-symbolic-factorization",
            hypothesis_id=hypothesis_id,
            tool_name="sympy_factor",
            status=ExperimentStatus.UNSUPPORTED,
            score_delta=0.0,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            notes="Unsupported symbolic factorization pattern.",
        )
    if parsed.modulus == 0:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-symbolic-factorization",
            hypothesis_id=hypothesis_id,
            tool_name="sympy_factor",
            status=ExperimentStatus.ERROR,
            score_delta=0.0,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim, "expression": parsed.expression},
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
        return _unsupported_experiment(
            claim,
            hypothesis_id,
            parsed,
            f"Unsupported symbolic factorization pattern: {exc}",
        )
    factored = factor_expression(expression)
    modulus = abs(parsed.modulus)
    if modulus > max_symbolic_modulus:
        return _unsupported_experiment(
            claim,
            hypothesis_id,
            parsed,
            f"Symbolic modulus {modulus} exceeds cap {max_symbolic_modulus}.",
        )

    symbol = next(iter(expression.free_symbols), sp.Symbol(variable))
    residue_evidence = _residue_evidence(expression, symbol, modulus)
    supported = all(item["remainder"] == 0 for item in residue_evidence)

    return ExperimentResult(
        id=f"E-{hypothesis_id}-symbolic-factorization",
        hypothesis_id=hypothesis_id,
        tool_name="sympy_factor",
        status=ExperimentStatus.SYMBOLIC_SUPPORT if supported else ExperimentStatus.UNSUPPORTED,
        score_delta=0.70 if supported else 0.0,
        verification_level=VerificationLevel.SYMBOLIC if supported else VerificationLevel.UNCHECKED,
        input_data={"claim": claim, "expression": parsed.expression},
        output_data={
            "factorization": sp.sstr(factored),
            "symbolic_argument": (
                [
                    (
                        "For integer polynomials, divisibility modulo m depends only "
                        "on n modulo m."
                    ),
                    f"All residue classes modulo {modulus} were checked.",
                ]
                if supported
                else []
            ),
            "residue_evidence": residue_evidence,
            "parsed_claim": parsed.model_dump(mode="json"),
        },
        notes=(
            "This is deterministic symbolic support, not a formal machine-checkable proof."
            if supported
            else "At least one residue class fails the divisibility check."
        ),
    )


def solve_univariate_polynomial_equation(
    claim: str,
    hypothesis_id: str,
    parsed_claim: ParsedClaim | None = None,
) -> ExperimentResult:
    parsed = parsed_claim or ClaimParser().parse(claim)
    if parsed.kind != ClaimKind.POLYNOMIAL_EQUATION or len(parsed.variables) != 1:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-algebra-solve",
            hypothesis_id=hypothesis_id,
            tool_name="algebra_solve",
            status=ExperimentStatus.UNSUPPORTED,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            notes="Unsupported algebra solving pattern.",
        )

    variable = parsed.variables[0]
    symbol = sp.Symbol(variable)
    try:
        lhs = parse_polynomial_expression(parsed.lhs or "", allowed_variables={variable})
        rhs = parse_polynomial_expression(parsed.rhs or "", allowed_variables={variable})
    except ValueError as exc:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-algebra-solve",
            hypothesis_id=hypothesis_id,
            tool_name="algebra_solve",
            status=ExperimentStatus.UNSUPPORTED,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            notes=f"Unsupported algebra solving pattern: {exc}",
        )
    equation_expr = sp.expand(lhs - rhs)
    solutions = sorted(sp.solve(sp.Eq(equation_expr, 0), symbol), key=sp.default_sort_key)
    verified = all(sp.simplify(equation_expr.subs(symbol, solution)) == 0 for solution in solutions)

    return ExperimentResult(
        id=f"E-{hypothesis_id}-algebra-solve",
        hypothesis_id=hypothesis_id,
        tool_name="algebra_solve",
        status=ExperimentStatus.PASSED if verified else ExperimentStatus.FAILED,
        score_delta=0.70 if verified else -0.70,
        verification_level=VerificationLevel.SYMBOLIC if verified else VerificationLevel.UNCHECKED,
        input_data={"claim": claim, "equation": f"{parsed.lhs} = {parsed.rhs}"},
        output_data={
            "solutions": [_serialize_solution(solution) for solution in solutions],
            "verified_by_substitution": verified,
            "normalized_claim": parsed.normalized_claim,
            "parsed_claim": parsed.model_dump(mode="json"),
        },
        notes="SymPy solved the univariate polynomial equation and verified the roots.",
    )


def rewrite_basic_square_inequality(
    claim: str,
    hypothesis_id: str,
    parsed_claim: ParsedClaim | None = None,
) -> ExperimentResult:
    parsed = parsed_claim or ClaimParser().parse(claim)
    if parsed.kind != ClaimKind.INEQUALITY or not parsed.variables:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-inequality-rewrite",
            hypothesis_id=hypothesis_id,
            tool_name="inequality_rewrite",
            status=ExperimentStatus.UNSUPPORTED,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            notes="Unsupported inequality rewrite pattern.",
        )

    variables = set(parsed.variables)
    try:
        lhs = parse_polynomial_expression(parsed.lhs or "", allowed_variables=variables)
        rhs = parse_polynomial_expression(parsed.rhs or "", allowed_variables=variables)
    except ValueError as exc:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-inequality-rewrite",
            hypothesis_id=hypothesis_id,
            tool_name="inequality_rewrite",
            status=ExperimentStatus.UNSUPPORTED,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={"claim": claim},
            output_data={"parsed_claim": parsed.model_dump(mode="json")},
            notes=f"Unsupported inequality rewrite pattern: {exc}",
        )
    operator = parsed.data.get("operator")
    expression = sp.expand(lhs - rhs if operator == ">=" else rhs - lhs)
    factored = sp.factor(expression)
    supported = _is_square_nonnegative(factored)

    return ExperimentResult(
        id=f"E-{hypothesis_id}-inequality-rewrite",
        hypothesis_id=hypothesis_id,
        tool_name="inequality_rewrite",
        status=ExperimentStatus.SYMBOLIC_SUPPORT if supported else ExperimentStatus.UNSUPPORTED,
        score_delta=0.70 if supported else 0.0,
        verification_level=VerificationLevel.SYMBOLIC if supported else VerificationLevel.UNCHECKED,
        input_data={"claim": claim},
        output_data={
            "rewritten": f"{sp.sstr(expression)} >= 0",
            "factorization": sp.sstr(factored),
            "symbolic_argument": f"{sp.sstr(factored)} is nonnegative for real variables.",
            "parsed_claim": parsed.model_dump(mode="json"),
        },
        notes=(
            "This is symbolic support, not a formal machine-checkable proof."
            if supported
            else "No supported square-based inequality rewrite was recognized."
        ),
    )


def _residue_evidence(
    expression: sp.Expr,
    symbol: sp.Symbol,
    modulus: int,
) -> list[dict[str, int]]:
    evidence: list[dict[str, int]] = []
    for residue in range(modulus):
        value = int(expression.subs(symbol, residue))
        evidence.append(
            {
                "residue": residue,
                "value": value,
                "remainder": value % modulus,
            }
        )
    return evidence


def _unsupported_experiment(
    claim: str,
    hypothesis_id: str,
    parsed: ParsedClaim,
    notes: str,
) -> ExperimentResult:
    return ExperimentResult(
        id=f"E-{hypothesis_id}-symbolic-factorization",
        hypothesis_id=hypothesis_id,
        tool_name="sympy_factor",
        status=ExperimentStatus.UNSUPPORTED,
        score_delta=0.0,
        verification_level=VerificationLevel.UNCHECKED,
        input_data={"claim": claim},
        output_data={"parsed_claim": parsed.model_dump(mode="json")},
        notes=notes,
    )


def _is_square_nonnegative(expression: sp.Expr) -> bool:
    expression = sp.factor(expression)
    if expression.is_number:
        return bool(expression.is_real and expression >= 0)
    if isinstance(expression, sp.Pow) and expression.exp == 2:
        return True
    if expression.is_Pow and expression.exp == 2:
        return True
    if expression.is_Mul:
        coefficient, terms = expression.as_coeff_Mul()
        if coefficient <= 0:
            return False
        return _is_square_nonnegative(sp.Mul(*terms))
    if expression.is_Add:
        return all(_is_square_nonnegative(term) for term in expression.args)
    return False


def _serialize_solution(solution: sp.Expr) -> int | str:
    if solution.is_Integer:
        return int(solution)
    return sp.sstr(solution)
