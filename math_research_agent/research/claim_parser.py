from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

import sympy as sp
from pydantic import Field
from sympy.parsing.sympy_parser import parse_expr

from math_research_agent.core.schemas import StrictBaseModel

PREDICATE_ALIASES: dict[str, str] = {
    "odd": "odd",
    "odds": "odd",
    "even": "even",
    "evens": "even",
    "prime": "prime",
    "primes": "prime",
    "composite": "composite",
    "composites": "composite",
    "positive": "positive",
    "positives": "positive",
    "negative": "negative",
    "negatives": "negative",
    "nonzero": "nonzero",
    "nonzeros": "nonzero",
    "non-zero": "nonzero",
    "integer": "integer",
    "integers": "integer",
}


class ClaimKind(StrEnum):
    DIVISIBILITY = "divisibility"
    PRIMALITY_UNIVERSAL = "primality_universal"
    POLYNOMIAL_EQUATION = "polynomial_equation"
    INEQUALITY = "inequality"
    UNKNOWN = "unknown"


class Quantifier(StrEnum):
    FOR_ALL = "for_all"
    EXISTS = "exists"
    NONE = "none"


class ParsedClaim(StrictBaseModel):
    original_claim: str
    normalized_claim: str
    kind: ClaimKind
    variables: list[str] = Field(default_factory=list)
    domain: str | None = None
    quantifier: Quantifier = Quantifier.NONE
    expression: str | None = None
    lhs: str | None = None
    rhs: str | None = None
    modulus: int | None = None
    predicate: str | None = None
    premise: str | None = None
    conclusion: str | None = None
    ambiguities: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)


class ClaimParser:
    def parse(self, claim: str) -> ParsedClaim:
        normalized = normalize_claim_text(claim)
        ambiguities: list[str] = []
        for parse_method in (
            self._parse_divisibility,
            self._parse_primality_universal,
            self._parse_equation,
            self._parse_inequality,
        ):
            try:
                parsed = parse_method(normalized)
            except ValueError as exc:
                ambiguities.append(str(exc))
                continue
            if parsed is not None:
                return parsed

        return ParsedClaim(
            original_claim=claim,
            normalized_claim=normalized,
            kind=ClaimKind.UNKNOWN,
            ambiguities=ambiguities or ["Could not parse claim into a supported typed form."],
        )

    def _parse_divisibility(self, claim: str) -> ParsedClaim | None:
        # Accept both postfix and prefix universal quantifiers:
        #   n^3 - n is divisible by 6 for every integer n
        #   for all integers n, n^3 - n is divisible by 6
        prefix_var: str | None = None
        prefix = re.match(
            r"^for\s+(?:every|all)\s+integers?\s+(?P<var>[a-z][a-z0-9_]*)\s*[,;:]?\s*(?P<body>.+)$",
            claim,
        )
        if prefix is not None:
            prefix_var = prefix.group("var")
            claim = prefix.group("body").strip()

        match = re.match(
            r"^(?P<expr>.+?)\s+is\s+divisible\s+by\s+(?P<modulus>-?\d+)"
            r"(?:\s+for\s+(?:every|all)\s+integers?\s+(?P<var>[a-z][a-z0-9_]*))?$",
            claim,
        )
        if match is None:
            divides = re.match(
                r"^(?P<modulus>-?\d+)\s+divides\s+(?P<expr>.+?)"
                r"(?:\s+for\s+(?:every|all)\s+integers?\s+(?P<var>[a-z][a-z0-9_]*))?$",
                claim,
            )
            match = divides
        if match is None:
            return None

        expr_text = match.group("expr")
        var = prefix_var or match.group("var") or _first_variable(expr_text)
        if var is None:
            return ParsedClaim(
                original_claim=claim,
                normalized_claim=claim,
                kind=ClaimKind.DIVISIBILITY,
                modulus=int(match.group("modulus")),
                ambiguities=["Could not identify divisibility variable."],
            )

        expr = parse_polynomial_expression(expr_text, allowed_variables={var})
        return ParsedClaim(
            original_claim=claim,
            normalized_claim=claim,
            kind=ClaimKind.DIVISIBILITY,
            variables=[var],
            domain="integers",
            quantifier=Quantifier.FOR_ALL,
            expression=sp.sstr(expr),
            modulus=int(match.group("modulus")),
            data={"sympy_expression": sp.sstr(expr), "variable": var},
        )

    def _parse_primality_universal(self, claim: str) -> ParsedClaim | None:
        predicate_match = re.match(
            r"^(?:all|every)\s+(?P<premise>[a-z-]+)"
            r"(?:\s+(?:numbers?|integers?))?\s+(?:are|is)\s+"
            r"(?P<conclusion>[a-z-]+)$",
            claim,
        )
        if predicate_match is not None:
            premise = canonical_predicate(predicate_match.group("premise"))
            conclusion = canonical_predicate(predicate_match.group("conclusion"))
            if premise is None or conclusion is None:
                return None
            return ParsedClaim(
                original_claim=claim,
                normalized_claim=claim,
                kind=ClaimKind.PRIMALITY_UNIVERSAL,
                variables=["n"],
                domain="integers",
                quantifier=Quantifier.FOR_ALL,
                predicate=conclusion,
                premise=premise,
                conclusion=conclusion,
            )

        match = re.match(
            r"^(?P<expr>.+?)\s+is\s+prime\s+for\s+all\s+(?P<var>[a-z][a-z0-9_]*)$",
            claim,
        )
        if match is None:
            return None

        var = match.group("var")
        expr = parse_polynomial_expression(match.group("expr"), allowed_variables={var})
        return ParsedClaim(
            original_claim=claim,
            normalized_claim=claim,
            kind=ClaimKind.PRIMALITY_UNIVERSAL,
            variables=[var],
            domain="integers",
            quantifier=Quantifier.FOR_ALL,
            expression=sp.sstr(expr),
            predicate="prime",
            premise="integer",
            conclusion="prime",
            data={"sympy_expression": sp.sstr(expr), "variable": var},
        )

    def _parse_equation(self, claim: str) -> ParsedClaim | None:
        if "=" not in claim or any(operator in claim for operator in (">=", "<=", ">", "<")):
            return None
        lhs_text, rhs_text = [part.strip() for part in claim.split("=", maxsplit=1)]
        variables = sorted(_variables_in_text(f"{lhs_text} {rhs_text}"))
        if len(variables) != 1:
            return None

        lhs = parse_polynomial_expression(lhs_text, allowed_variables=set(variables))
        rhs = parse_polynomial_expression(rhs_text, allowed_variables=set(variables))
        return ParsedClaim(
            original_claim=claim,
            normalized_claim=claim,
            kind=ClaimKind.POLYNOMIAL_EQUATION,
            variables=variables,
            quantifier=Quantifier.NONE,
            lhs=sp.sstr(lhs),
            rhs=sp.sstr(rhs),
            data={"sympy_lhs": sp.sstr(lhs), "sympy_rhs": sp.sstr(rhs)},
        )

    def _parse_inequality(self, claim: str) -> ParsedClaim | None:
        match = re.match(r"^(?P<lhs>.+?)\s*(?P<op>>=|<=)\s*(?P<rhs>.+)$", claim)
        if match is None:
            return None

        text = f"{match.group('lhs')} {match.group('rhs')}"
        variables = sorted(_variables_in_text(text))
        if not variables:
            return None

        lhs = parse_polynomial_expression(match.group("lhs"), allowed_variables=set(variables))
        rhs = parse_polynomial_expression(match.group("rhs"), allowed_variables=set(variables))
        return ParsedClaim(
            original_claim=claim,
            normalized_claim=claim,
            kind=ClaimKind.INEQUALITY,
            variables=variables,
            domain="reals",
            quantifier=Quantifier.FOR_ALL,
            lhs=sp.sstr(lhs),
            rhs=sp.sstr(rhs),
            data={
                "operator": match.group("op"),
                "sympy_lhs": sp.sstr(lhs),
                "sympy_rhs": sp.sstr(rhs),
            },
        )


def normalize_claim_text(text: str) -> str:
    normalized = text.strip().rstrip(".")
    normalized = (
        normalized.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("³", "^3")
        .replace("²", "^2")
        .replace("¹", "^1")
    )
    normalized = re.sub(
        r"^\s*find\s+(?:a\s+)?counterexample\s+(?:to\s+)?",
        "",
        normalized,
        flags=re.IGNORECASE,
    )
    normalized = re.sub(r"^\s*solve\s+", "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(
        r"^\s*(prove|show|verify|test)\s+(?:that\s+)?",
        "",
        normalized,
        flags=re.IGNORECASE,
    )
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip().lower()


def parse_polynomial_expression(
    expression_text: str,
    allowed_variables: set[str] | None = None,
) -> sp.Expr:
    allowed = allowed_variables or set(_variables_in_text(expression_text))
    if not allowed:
        allowed = set("abcdefghijklmnopqrstuvwxyz")
    if not all(re.fullmatch(r"[a-z][a-z0-9_]*", variable) for variable in allowed):
        raise ValueError("Only simple identifier variables are supported.")

    prepared = _prepare_expression_text(expression_text, allowed)
    variables = _variables_in_text(prepared)
    unknown_variables = variables - allowed
    if unknown_variables:
        raise ValueError(f"Unsupported variables: {sorted(unknown_variables)}")

    local_dict = {variable: sp.Symbol(variable) for variable in allowed}
    try:
        parsed = parse_expr(
            prepared,
            local_dict=local_dict,
            global_dict={"Integer": sp.Integer, "Symbol": sp.Symbol},
            evaluate=True,
        )
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid polynomial expression: {expression_text!r}") from exc

    if not isinstance(parsed, sp.Expr):
        raise ValueError("Parsed value is not a SymPy expression.")
    if parsed.atoms(sp.Function):
        raise ValueError("Function calls are not allowed in polynomial expressions.")
    if any(symbol.name not in allowed for symbol in parsed.free_symbols):
        raise ValueError("Expression contains variables outside the allowed set.")
    allowed_symbols = [local_dict[variable] for variable in sorted(allowed)]
    if not parsed.is_polynomial(*allowed_symbols):
        raise ValueError("Expression is not polynomial in the allowed variables.")
    return parsed


def parsed_claim_from_metadata(metadata: dict[str, Any]) -> ParsedClaim | None:
    raw = metadata.get("parsed_claim")
    if raw is None:
        return None
    return ParsedClaim.model_validate(raw)


def _prepare_expression_text(
    expression_text: str,
    allowed_variables: set[str],
) -> str:
    text = expression_text.strip().lower().replace("^", "**")
    if not re.fullmatch(r"[a-z0-9_+\-*/()\s*]+", text):
        raise ValueError("Expression contains unsupported characters.")
    if any(fragment in text for fragment in ("__", ".", "[", "]", "{", "}", ",")):
        raise ValueError("Expression contains unsafe syntax.")

    compact = re.sub(r"\s+", "", text)
    tokens = _tokenize_expression(compact, allowed_variables)
    return _join_with_implicit_multiplication(tokens)


def _tokenize_expression(text: str, allowed_variables: set[str] | None) -> list[str]:
    tokens: list[str] = []
    variables_by_length = sorted(allowed_variables or set(), key=len, reverse=True)
    index = 0
    while index < len(text):
        char = text[index]
        if char.isdigit():
            end = index + 1
            while end < len(text) and text[end].isdigit():
                end += 1
            tokens.append(text[index:end])
            index = end
            continue
        if char.isalpha():
            matched = None
            for variable in variables_by_length:
                if text.startswith(variable, index):
                    matched = variable
                    break
            if matched is not None:
                tokens.append(matched)
                index += len(matched)
                continue
            if allowed_variables is not None and all(
                len(variable) == 1 for variable in allowed_variables
            ):
                tokens.append(char)
                index += 1
                continue
            end = index + 1
            while end < len(text) and (
                text[end].isalpha() or text[end].isdigit() or text[end] == "_"
            ):
                end += 1
            tokens.append(text[index:end])
            index = end
            continue
        if char == "*" and index + 1 < len(text) and text[index + 1] == "*":
            tokens.append("**")
            index += 2
            continue
        tokens.append(char)
        index += 1
    return tokens


def _join_with_implicit_multiplication(tokens: list[str]) -> str:
    result: list[str] = []
    for index, token in enumerate(tokens):
        result.append(token)
        if index == len(tokens) - 1:
            continue
        next_token = tokens[index + 1]
        if _needs_implicit_multiplication(token, next_token):
            result.append("*")
    return "".join(result)


def _needs_implicit_multiplication(left: str, right: str) -> bool:
    if left in {"*", "**", "+", "-", "/", "("} or right in {"*", "**", "+", "-", "/", ")"}:
        return False
    if left.isdigit() and (_is_identifier(right) or right == "("):
        return True
    if _is_identifier(left) and (_is_identifier(right) or right == "(" or right.isdigit()):
        return True
    return left == ")" and (_is_identifier(right) or right.isdigit() or right == "(")


def _variables_in_text(text: str) -> set[str]:
    identifiers = re.findall(r"[a-z][a-z0-9_]*", text.lower())
    single_letter_variables = {identifier for identifier in identifiers if len(identifier) == 1}
    return {
        identifier
        for identifier in identifiers
        if len(identifier) == 1
        or not single_letter_variables
        or not all(char in single_letter_variables for char in identifier)
    }


def _first_variable(text: str) -> str | None:
    variables = sorted(_variables_in_text(text))
    return variables[0] if variables else None


def canonical_predicate(text: str) -> str | None:
    return PREDICATE_ALIASES.get(text.strip().lower())


def _is_identifier(token: str) -> bool:
    return re.fullmatch(r"[a-z][a-z0-9_]*", token) is not None
