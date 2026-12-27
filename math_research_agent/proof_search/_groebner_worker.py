from __future__ import annotations

import hashlib
import json
import re
import sys
from typing import Any

import sympy as sp


_MAX_INPUT_CHARS = 2_000_000
_MAX_EQUALITIES = 32
_MAX_COEFFICIENTS_PER_EQUALITY = 512
_MAX_RATIONAL_DIGITS = 256
_MAX_CANDIDATE_VALUES = 128
_MAX_CANDIDATE_INTEGER_DIGITS = 100
_MAX_BASIS_CHARS = 20_000


def _integer_digits(value: int) -> int:
    return len(str(abs(value)))


def compute(payload: dict[str, Any]) -> dict[str, Any]:
    variable_name = str(payload["variable"])
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", variable_name):
        raise ValueError("invalid variable")
    x = sp.Symbol(variable_name)
    u = sp.Symbol("__mra_inverse")
    raw_equalities = payload.get("equality_coefficients")
    if not isinstance(raw_equalities, list) or not raw_equalities:
        raise ValueError("missing equality coefficient vectors")
    if len(raw_equalities) > _MAX_EQUALITIES:
        raise ValueError("too many equality coefficient vectors")
    equalities: list[sp.Expr] = []
    for raw_coefficients in raw_equalities:
        if not isinstance(raw_coefficients, list) or not raw_coefficients:
            raise ValueError("invalid equality coefficient vector")
        if len(raw_coefficients) > _MAX_COEFFICIENTS_PER_EQUALITY:
            raise ValueError("equality coefficient vector is too large")
        coefficients: list[sp.Rational] = []
        for item in raw_coefficients:
            if (
                not isinstance(item, list)
                or len(item) != 2
                or isinstance(item[0], bool)
                or isinstance(item[1], bool)
                or not isinstance(item[0], int)
                or not isinstance(item[1], int)
                or item[1] == 0
            ):
                raise ValueError("invalid rational coefficient")
            if (
                _integer_digits(item[0]) > _MAX_RATIONAL_DIGITS
                or _integer_digits(item[1]) > _MAX_RATIONAL_DIGITS
            ):
                raise ValueError("rational coefficient exceeds digit limit")
            coefficients.append(sp.Rational(item[0], item[1]))
        degree = len(coefficients) - 1
        expression = sp.Add(
            *(coefficient * x ** (degree - index) for index, coefficient in enumerate(coefficients))
        )
        equalities.append(sp.Poly(expression, x, domain=sp.QQ).as_expr())
    raw_candidate_values = payload.get("candidate_values")
    if not isinstance(raw_candidate_values, list):
        raise ValueError("candidate_values must be a list")
    if len(raw_candidate_values) > _MAX_CANDIDATE_VALUES:
        raise ValueError("too many candidate values")
    candidate_values: list[sp.Integer] = []
    for value in raw_candidate_values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("candidate value must be an integer")
        if _integer_digits(value) > _MAX_CANDIDATE_INTEGER_DIGITS:
            raise ValueError("candidate integer exceeds digit limit")
        candidate_values.append(sp.Integer(value))
    complement = sp.Integer(1)
    for value in candidate_values:
        complement *= x - value
    generators = [*equalities, u * complement - 1]
    basis = sp.groebner(generators, u, x, order="lex", domain=sp.QQ)
    basis_exprs = [sp.expand(item.as_expr()) for item in basis.polys]
    unit_ideal = any(
        not expression.free_symbols and expression != 0 for expression in basis_exprs
    )

    max_basis_chars = min(
        _MAX_BASIS_CHARS,
        max(256, int(payload.get("max_basis_chars", _MAX_BASIS_CHARS))),
    )
    digest = hashlib.sha256()
    basis_preview: list[str] = []
    used = 0
    truncated = False
    for expression in basis_exprs:
        text = sp.sstr(expression)
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
        if used + len(text) <= max_basis_chars:
            basis_preview.append(text)
            used += len(text)
        else:
            truncated = True
    if truncated:
        basis_preview.append("<basis-truncated>")
    return {
        "ok": True,
        "unit_ideal": bool(unit_ideal),
        "basis": basis_preview,
        "basis_truncated": truncated,
        "basis_polynomial_count": len(basis_exprs),
        "basis_digest": digest.hexdigest(),
    }


def main() -> None:
    try:
        raw = sys.stdin.read(_MAX_INPUT_CHARS + 1)
        if len(raw) > _MAX_INPUT_CHARS:
            raise ValueError("worker input exceeds size limit")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        result = compute(payload)
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
