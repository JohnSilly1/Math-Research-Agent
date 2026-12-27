from __future__ import annotations

import re

import sympy as sp

from math_research_agent.core.schemas import LeanTranslation
from math_research_agent.research.claim_parser import ClaimKind, ParsedClaim


class FormalTranslationError(ValueError):
    """The claim cannot be translated without changing its meaning."""


class Lean4Translator:
    name = "lean4-conservative-translator-v1"

    def translate(self, claim: ParsedClaim, *, theorem_name: str = "mra_claim") -> LeanTranslation:
        safe_name = _safe_identifier(theorem_name)
        if claim.kind == ClaimKind.DIVISIBILITY:
            statement = self._translate_divisibility(claim, safe_name)
        elif claim.kind == ClaimKind.INEQUALITY:
            statement = self._translate_inequality(claim, safe_name)
        else:
            raise FormalTranslationError(
                f"Claim kind {claim.kind.value!r} has no conservative Lean translation."
            )
        return LeanTranslation(
            theorem_name=safe_name,
            theorem_statement=statement,
            imports=["Mathlib"],
            translator=self.name,
            source_claim=claim.normalized_claim,
        )

    def _translate_divisibility(self, claim: ParsedClaim, theorem_name: str) -> str:
        if len(claim.variables) != 1 or claim.expression is None or claim.modulus is None:
            raise FormalTranslationError("Divisibility claim is missing typed fields.")
        variable = _safe_identifier(claim.variables[0])
        expr = sp.sympify(claim.expression, locals={variable: sp.Symbol(variable)})
        lean_expr = _sympy_to_lean(expr, set(claim.variables))
        modulus = claim.modulus
        return (
            f"theorem {theorem_name} ({variable} : ℤ) : "
            f"({modulus} : ℤ) ∣ {lean_expr}"
        )

    def _translate_inequality(self, claim: ParsedClaim, theorem_name: str) -> str:
        if claim.lhs is None or claim.rhs is None or not claim.variables:
            raise FormalTranslationError("Inequality claim is missing typed fields.")
        variables = [_safe_identifier(variable) for variable in claim.variables]
        locals_map = {variable: sp.Symbol(variable) for variable in variables}
        lhs = _sympy_to_lean(sp.sympify(claim.lhs, locals=locals_map), set(variables))
        rhs = _sympy_to_lean(sp.sympify(claim.rhs, locals=locals_map), set(variables))
        operator = claim.data.get("operator")
        lean_operator = {">=": "≥", "<=": "≤"}.get(operator)
        if lean_operator is None:
            raise FormalTranslationError("Only <= and >= inequalities are supported.")
        binders = " ".join(variables)
        return f"theorem {theorem_name} ({binders} : ℝ) : {lhs} {lean_operator} {rhs}"


def _safe_identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        raise FormalTranslationError(f"Unsafe Lean identifier: {value!r}.")
    return value


def _sympy_to_lean(expr: sp.Expr, variables: set[str]) -> str:
    if expr.is_Integer:
        return str(int(expr))
    if expr.is_Symbol:
        name = str(expr)
        if name not in variables:
            raise FormalTranslationError(f"Unexpected symbol {name!r} in expression.")
        return _safe_identifier(name)
    if expr.is_Add:
        args = list(expr.as_ordered_terms())
        rendered = _sympy_to_lean(args[0], variables)
        for arg in args[1:]:
            if arg.could_extract_minus_sign():
                rendered = f"({rendered} - {_sympy_to_lean(-arg, variables)})"
            else:
                rendered = f"({rendered} + {_sympy_to_lean(arg, variables)})"
        return rendered
    if expr.is_Mul:
        coefficient, rest = expr.as_coeff_Mul()
        if coefficient == -1:
            return f"(-{_sympy_to_lean(rest, variables)})"
        factors = (
            _sympy_to_lean(arg, variables)
            for arg in expr.as_ordered_factors()
        )
        return "(" + " * ".join(factors) + ")"
    if expr.is_Pow:
        base, exponent = expr.args
        if not exponent.is_Integer or int(exponent) < 0:
            raise FormalTranslationError("Only nonnegative integer powers are supported.")
        return f"({_sympy_to_lean(base, variables)} ^ {int(exponent)})"
    raise FormalTranslationError(f"Unsupported SymPy node: {type(expr).__name__}.")
