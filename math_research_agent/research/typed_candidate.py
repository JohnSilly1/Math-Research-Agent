from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from itertools import permutations, product
from typing import Any

import sympy as sp
from sympy.core.relational import Relational
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from math_research_agent.core.schemas import (
    ProblemSpec,
    ProblemTaskKind,
    TypedCandidate,
    TypedCandidateRepresentation,
    TypedFunctionFamily,
)
from math_research_agent.llm.schemas import (
    FunctionFamilyProposal,
    StructuredCandidateKind,
    StructuredCandidateProposal,
)

_TYPED_CANDIDATE_VERSION = "typed-candidate-v3"
_PARSER_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)
_ALLOWED_FUNCTIONS: dict[str, Any] = {
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "ceiling": sp.ceiling,
    "ceil": sp.ceiling,
    "cos": sp.cos,
    "exp": sp.exp,
    "floor": sp.floor,
    "log": sp.log,
    "sin": sp.sin,
    "sqrt": sp.sqrt,
    "tan": sp.tan,
}
_MAX_EXPRESSION_CHARS = 2_000
_MAX_EXPRESSION_OPERATIONS = 256
_MAX_FREE_PARAMETERS = 6
_MAX_INTEGER_LITERAL_DIGITS = 100
_MAX_INTEGER_EXPONENT = 1_000

_TRANSIENT_STRUCTURED_KEYS = {
    "adapter",
    "ansatz_residual",
    "coefficient_factor",
    "discovery_range",
    "sample_range",
    "search_range",
    "tested_range",
}


class TypedCandidateParseError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}:{detail}")


class TypedCandidateParser:
    """Parse one synthesis answer into the representation used by every downstream layer.

    Admission, semantic identity, evidence ownership, and deterministic tools all consume the same
    ``TypedCandidate``.  Text is parsed exactly once.  A candidate is executable only when this
    parser succeeds; downstream tools must not reinterpret the original prose independently.
    """

    def parse(
        self,
        problem: ProblemSpec,
        *,
        candidate_answer: str | None,
        candidate_kind: str | None,
        structured_data: Mapping[str, Any] | None,
        fallback_claim: str,
    ) -> TypedCandidate:
        typed = self.parse_fields(
            task_kind=problem.task_kind,
            candidate_answer=candidate_answer,
            candidate_kind=candidate_kind,
            structured_data=structured_data,
            fallback_claim=fallback_claim,
        )
        if typed.representation is TypedCandidateRepresentation.FUNCTION_FAMILY_SET:
            typed = typed.model_copy(
                update={
                    "families": _normalize_target_function(problem, list(typed.families))
                },
                deep=True,
            )
        return typed

    def parse_fields(
        self,
        *,
        task_kind: ProblemTaskKind,
        candidate_answer: str | None,
        candidate_kind: str | None,
        structured_data: Mapping[str, Any] | None,
        fallback_claim: str,
    ) -> TypedCandidate:
        answer = (candidate_answer or "").strip()
        if not answer:
            raise TypedCandidateParseError(
                "missing_candidate_answer",
                "A synthesis candidate must contain an explicit answer.",
            )
        structured = dict(structured_data or {})
        source_digest = typed_candidate_source_digest(
            task_kind=task_kind,
            candidate_answer=answer,
            candidate_kind=candidate_kind,
            structured_data=structured,
            fallback_claim=fallback_claim,
        )

        if task_kind in {ProblemTaskKind.FIND_ALL, ProblemTaskKind.CLASSIFY}:
            values = _parse_integer_set(answer, structured)
            if values is None:
                raise TypedCandidateParseError(
                    "unsupported_classification_shape",
                    "No explicit finite integer set or exact integer classification was parsed.",
                )
            canonical_payload = {
                "version": _TYPED_CANDIDATE_VERSION,
                "task_kind": task_kind.value,
                "representation": TypedCandidateRepresentation.INTEGER_SET.value,
                "values": values,
            }
            return TypedCandidate(
                task_kind=task_kind,
                representation=TypedCandidateRepresentation.INTEGER_SET,
                candidate_kind=_normalize_text(candidate_kind or ""),
                raw_answer=answer,
                source_digest=source_digest,
                integer_values=values,
                structured_data=_project_structured_data(structured),
                canonical_payload=canonical_payload,
            )

        if task_kind in {ProblemTaskKind.OPTIMIZE_MIN, ProblemTaskKind.OPTIMIZE_MAX}:
            raw_formula = _extract_formula(answer, structured)
            expression, canonical, variables = _parse_formula(raw_formula)
            canonical_payload = {
                "version": _TYPED_CANDIDATE_VERSION,
                "task_kind": task_kind.value,
                "representation": TypedCandidateRepresentation.FORMULA.value,
                "formula": canonical,
            }
            return TypedCandidate(
                task_kind=task_kind,
                representation=TypedCandidateRepresentation.FORMULA,
                candidate_kind=_normalize_text(candidate_kind or ""),
                raw_answer=answer,
                source_digest=source_digest,
                formula_expression=expression,
                canonical_formula=canonical,
                formula_variables=variables,
                structured_data=_project_structured_data(structured),
                canonical_payload=canonical_payload,
            )

        if task_kind is ProblemTaskKind.FUNCTIONAL_EQUATION:
            families = _parse_function_families(answer, structured)
            if not families:
                raise TypedCandidateParseError(
                    "no_explicit_function_family",
                    "No schema-valid explicit function family was parsed.",
                )
            canonical_families = sorted(
                (
                    {
                        "expression": family.canonical_expression,
                        "constraints": sorted(family.canonical_constraints),
                    }
                    for family in families
                ),
                key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
            )
            canonical_payload = {
                "version": _TYPED_CANDIDATE_VERSION,
                "task_kind": task_kind.value,
                "representation": TypedCandidateRepresentation.FUNCTION_FAMILY_SET.value,
                "families": canonical_families,
            }
            return TypedCandidate(
                task_kind=task_kind,
                representation=TypedCandidateRepresentation.FUNCTION_FAMILY_SET,
                candidate_kind=_normalize_text(candidate_kind or ""),
                raw_answer=answer,
                source_digest=source_digest,
                families=families,
                structured_data=_project_structured_data(structured),
                canonical_payload=canonical_payload,
            )

        projected = _project_structured_data(structured)
        if projected:
            canonical_payload = {
                "version": _TYPED_CANDIDATE_VERSION,
                "task_kind": task_kind.value,
                "representation": TypedCandidateRepresentation.STRUCTURED_CLASSIFICATION.value,
                "candidate_kind": _normalize_text(candidate_kind or ""),
                "data": projected,
            }
            return TypedCandidate(
                task_kind=task_kind,
                representation=TypedCandidateRepresentation.STRUCTURED_CLASSIFICATION,
                candidate_kind=_normalize_text(candidate_kind or ""),
                raw_answer=answer,
                source_digest=source_digest,
                structured_data=projected,
                canonical_payload=canonical_payload,
                parse_diagnostics=["No task-specific parser was available; structured data retained."],
            )

        raise TypedCandidateParseError(
            "unsupported_candidate_shape",
            f"No typed candidate parser is available for task kind {task_kind.value!r}.",
        )


def _normalize_target_function(
    problem: ProblemSpec,
    families: list[TypedFunctionFamily],
) -> list[TypedFunctionFamily]:
    """Alpha-normalize the name of the unknown function to the source binder.

    In a synthesis answer, ``h(t)=...`` and ``g(x)=...`` can denote the same family; the function
    name is a bound label, not a second mathematical object.  Mixed names inside one proposal are
    still rejected before this normalization because they may describe several functions.
    """

    if not families or problem.research_contract is None:
        return families
    target = problem.research_contract.target_function
    if target is None:
        return families
    return [
        family.model_copy(update={"function_name": target.lower()}, deep=True)
        for family in families
    ]


def _validate_supported_total_real_expression(expression: sp.Expr) -> None:
    """Admit only families whose R->R totality is mechanically safe for this adapter.

    The functional-equation verifier can soundly handle polynomials and compositions of known
    total real functions.  It must not silently certify expressions such as ``1/x``, ``sqrt(x)``,
    ``log(x)``, or ``tan(x)`` as functions on all of R.  More sophisticated domain proofs can be
    added as a separate adapter later.
    """

    if expression.has(sp.zoo, sp.oo, -sp.oo, sp.nan, sp.I):
        raise TypedCandidateParseError(
            "non_real_or_undefined_function_family",
            "The proposed family contains a non-real or undefined constant.",
        )
    forbidden_totality_calls = [
        function
        for function in expression.atoms(sp.Function)
        if function.func in {sp.log, sp.tan}
    ]
    if forbidden_totality_calls:
        raise TypedCandidateParseError(
            "unsupported_global_real_domain",
            "The current verifier cannot certify log/tan families as total on all real inputs.",
        )
    for power in expression.atoms(sp.Pow):
        exponent = sp.simplify(power.exp)
        if exponent.is_Integer and int(exponent) >= 0:
            continue
        if not power.free_symbols and power.is_real is True and power.is_finite is True:
            continue
        raise TypedCandidateParseError(
            "unsupported_global_real_domain",
            "The current verifier cannot certify symbolic denominators or non-integer powers "
            "as total real functions.",
        )
    if expression.is_real is False or expression.is_finite is False:
        raise TypedCandidateParseError(
            "non_real_or_undefined_function_family",
            "The proposed family is not a finite real expression.",
        )


def structured_candidate_fields(
    proposal: StructuredCandidateProposal,
) -> tuple[str, str, dict[str, Any]]:
    """Return deterministic legacy display fields for reports and integrity checks.

    The structured payload remains authoritative.  These fields are derived, never parsed back
    into the executable candidate on the production path.
    """

    payload = proposal.model_dump(mode="json")
    kind = proposal.kind.value
    if proposal.kind is StructuredCandidateKind.INTEGER_SET:
        values = sorted(set(proposal.integer_values or []))
        answer = "{" + ", ".join(str(value) for value in values) + "}" if values else "∅"
    elif proposal.kind is StructuredCandidateKind.FORMULA:
        answer = str(proposal.formula)
    elif proposal.kind is StructuredCandidateKind.FUNCTION_FAMILY_SET:
        rendered: list[str] = []
        for family in proposal.function_families or []:
            item = f"{family.function_name}({family.variable})={family.expression}"
            if family.constraints:
                item += ", " + ", ".join(
                    constraint.expression for constraint in family.constraints
                )
            rendered.append(item)
        answer = " or ".join(rendered) if rendered else "∅"
    else:
        answer = json.dumps(
            proposal.classification_data,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    return answer, kind, {"candidate": payload}


def materialize_structured_candidate(
    problem: ProblemSpec,
    proposal: StructuredCandidateProposal,
    *,
    fallback_claim: str,
) -> tuple[TypedCandidate, str, str, dict[str, Any]]:
    """Validate a structured LLM candidate and build the sole executable representation."""

    answer, candidate_kind, structured_data = structured_candidate_fields(proposal)
    source_digest = typed_candidate_source_digest(
        task_kind=problem.task_kind,
        candidate_answer=answer,
        candidate_kind=candidate_kind,
        structured_data=structured_data,
        fallback_claim=fallback_claim,
    )

    if proposal.kind is StructuredCandidateKind.INTEGER_SET:
        if problem.task_kind not in {ProblemTaskKind.FIND_ALL, ProblemTaskKind.CLASSIFY}:
            raise TypedCandidateParseError(
                "structured_kind_task_mismatch",
                "integer_set is only executable for find-all or classification tasks.",
            )
        values = sorted(set(proposal.integer_values or []))
        canonical_payload = {
            "version": _TYPED_CANDIDATE_VERSION,
            "task_kind": problem.task_kind.value,
            "representation": TypedCandidateRepresentation.INTEGER_SET.value,
            "values": values,
        }
        return (
            TypedCandidate(
                task_kind=problem.task_kind,
                representation=TypedCandidateRepresentation.INTEGER_SET,
                candidate_kind=candidate_kind,
                raw_answer=answer,
                source_digest=source_digest,
                integer_values=values,
                structured_data=structured_data,
                canonical_payload=canonical_payload,
                parse_diagnostics=["materialized_from_structured_candidate"],
            ),
            answer,
            candidate_kind,
            structured_data,
        )

    if proposal.kind is StructuredCandidateKind.FORMULA:
        if problem.task_kind not in {ProblemTaskKind.OPTIMIZE_MIN, ProblemTaskKind.OPTIMIZE_MAX}:
            raise TypedCandidateParseError(
                "structured_kind_task_mismatch",
                "formula is only executable for optimization tasks.",
            )
        expression, canonical, variables = _parse_formula(str(proposal.formula))
        canonical_payload = {
            "version": _TYPED_CANDIDATE_VERSION,
            "task_kind": problem.task_kind.value,
            "representation": TypedCandidateRepresentation.FORMULA.value,
            "formula": canonical,
        }
        return (
            TypedCandidate(
                task_kind=problem.task_kind,
                representation=TypedCandidateRepresentation.FORMULA,
                candidate_kind=candidate_kind,
                raw_answer=answer,
                source_digest=source_digest,
                formula_expression=expression,
                canonical_formula=canonical,
                formula_variables=variables,
                structured_data=structured_data,
                canonical_payload=canonical_payload,
                parse_diagnostics=["materialized_from_structured_candidate"],
            ),
            answer,
            candidate_kind,
            structured_data,
        )

    if proposal.kind is StructuredCandidateKind.FUNCTION_FAMILY_SET:
        if problem.task_kind is not ProblemTaskKind.FUNCTIONAL_EQUATION:
            raise TypedCandidateParseError(
                "structured_kind_task_mismatch",
                "function_family_set is only executable for functional equations.",
            )
        families = [_typed_family_from_structured(spec) for spec in proposal.function_families or []]
        function_names = {family.function_name for family in families}
        if families and len(function_names) != 1:
            raise TypedCandidateParseError(
                "mixed_function_names",
                "A function-family candidate must describe one target function consistently.",
            )
        families = _normalize_target_function(problem, families)
        by_fingerprint: dict[str, TypedFunctionFamily] = {}
        for family in families:
            fingerprint = json.dumps(
                {
                    "expression": family.canonical_expression,
                    "constraints": sorted(family.canonical_constraints),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            by_fingerprint.setdefault(fingerprint, family)
        families = sorted(
            by_fingerprint.values(),
            key=lambda family: (
                family.canonical_expression,
                tuple(sorted(family.canonical_constraints)),
            ),
        )
        canonical_families = [
            {
                "expression": family.canonical_expression,
                "constraints": sorted(family.canonical_constraints),
            }
            for family in families
        ]
        canonical_payload = {
            "version": _TYPED_CANDIDATE_VERSION,
            "task_kind": problem.task_kind.value,
            "representation": TypedCandidateRepresentation.FUNCTION_FAMILY_SET.value,
            "families": canonical_families,
        }
        return (
            TypedCandidate(
                task_kind=problem.task_kind,
                representation=TypedCandidateRepresentation.FUNCTION_FAMILY_SET,
                candidate_kind=candidate_kind,
                raw_answer=answer,
                source_digest=source_digest,
                families=families,
                structured_data=structured_data,
                canonical_payload=canonical_payload,
                parse_diagnostics=["materialized_from_structured_candidate"],
            ),
            answer,
            candidate_kind,
            structured_data,
        )

    if problem.task_kind is not ProblemTaskKind.CLASSIFY:
        raise TypedCandidateParseError(
            "structured_kind_task_mismatch",
            "structured_classification is only executable for classification tasks.",
        )
    projected = _json_safe(proposal.classification_data or {})
    canonical_payload = {
        "version": _TYPED_CANDIDATE_VERSION,
        "task_kind": problem.task_kind.value,
        "representation": TypedCandidateRepresentation.STRUCTURED_CLASSIFICATION.value,
        "candidate_kind": candidate_kind,
        "data": projected,
    }
    return (
        TypedCandidate(
            task_kind=problem.task_kind,
            representation=TypedCandidateRepresentation.STRUCTURED_CLASSIFICATION,
            candidate_kind=candidate_kind,
            raw_answer=answer,
            source_digest=source_digest,
            structured_data=structured_data,
            canonical_payload=canonical_payload,
            parse_diagnostics=["materialized_from_structured_candidate"],
        ),
        answer,
        candidate_kind,
        structured_data,
    )


def _typed_family_from_structured(spec: FunctionFamilyProposal) -> TypedFunctionFamily:
    reserved = sorted(
        {spec.variable, *spec.parameters}.intersection(_ALLOWED_FUNCTIONS)
    )
    if reserved:
        raise TypedCandidateParseError(
            "reserved_symbol_name",
            "Variables and parameters cannot shadow supported function names: "
            + ", ".join(reserved),
        )
    if "=" in spec.expression or re.search(r"\b[A-Za-z][A-Za-z0-9_]*\s*\(", spec.expression):
        # Function calls such as sin(x) are allowed; only an assignment-like target declaration
        # is forbidden.  The schema expression is the right-hand side by contract.
        if "=" in spec.expression:
            raise TypedCandidateParseError(
                "structured_family_expression_must_be_rhs",
                "FunctionFamilyProposal.expression must contain only the right-hand side.",
            )
    expression = _safe_sympify(spec.expression, preferred_variable=spec.variable)
    variable_symbol = next(
        (symbol for symbol in expression.free_symbols if symbol.name == spec.variable),
        sp.Symbol(spec.variable, real=True),
    )
    parameter_symbols = [sp.Symbol(name, real=True) for name in spec.parameters]
    allowed_names = {spec.variable, *spec.parameters}
    unknown = sorted(symbol.name for symbol in expression.free_symbols if symbol.name not in allowed_names)
    if unknown:
        raise TypedCandidateParseError(
            "undeclared_function_parameters",
            "Expression contains undeclared symbols: " + ", ".join(unknown),
        )
    unused = sorted(name for name in spec.parameters if name not in {s.name for s in expression.free_symbols})
    if unused:
        raise TypedCandidateParseError(
            "unused_function_parameters",
            "Declared parameters are unused: " + ", ".join(unused),
        )
    raw_constraints = [constraint.expression.strip() for constraint in spec.constraints]
    expression, parameter_symbols, raw_constraints = _collapse_exact_parameter_equalities(
        expression,
        parameters=parameter_symbols,
        constraints=raw_constraints,
    )
    _validate_supported_total_real_expression(expression)
    (
        normalized_expression,
        canonical_expression,
        parameter_names,
        normalized_constraints,
        canonical_constraints,
    ) = _canonicalize_structured_function_family(
        expression,
        variable_symbol=variable_symbol,
        free_parameters=parameter_symbols,
        constraints=raw_constraints,
    )
    degree: int | None
    try:
        degree = int(sp.Poly(normalized_expression, variable_symbol).degree())
    except Exception:
        degree = None
    family_kind = (
        "constant"
        if degree == 0
        else "affine"
        if degree == 1
        else "polynomial"
        if degree is not None
        else "non_polynomial"
    )
    return TypedFunctionFamily(
        function_name=spec.function_name.lower(),
        variable=spec.variable,
        raw_expression=spec.expression,
        expression=sp.sstr(normalized_expression),
        canonical_expression=canonical_expression,
        parameters=parameter_names,
        parameter_constraints=normalized_constraints,
        canonical_constraints=canonical_constraints,
        polynomial_degree=degree,
        family_kind=family_kind,
    )


def _canonicalize_structured_function_family(
    expression: sp.Expr,
    *,
    variable_symbol: sp.Symbol,
    free_parameters: list[sp.Symbol],
    constraints: list[str],
) -> tuple[sp.Expr, str, list[str], list[str], list[str]]:
    canonical_variable = sp.Symbol("v0", real=True)
    if not free_parameters:
        if constraints:
            raise TypedCandidateParseError(
                "constraint_without_parameter",
                "A parameter-free family cannot contain parameter constraints.",
            )
        normalized = sp.expand(expression)
        canonical = sp.srepr(normalized.xreplace({variable_symbol: canonical_variable}))
        return normalized, canonical, [], [], []

    canonical_parameters = [sp.Symbol(f"p{index}", real=True) for index in range(len(free_parameters))]
    candidates: list[tuple[tuple[str, tuple[str, ...]], sp.Expr, list[str], list[str], list[str]]] = []
    for ordering in permutations(free_parameters):
        replacements = dict(zip(ordering, canonical_parameters, strict=True))
        normalized = sp.expand(expression.xreplace(replacements))
        canonical_expression = sp.srepr(normalized.xreplace({variable_symbol: canonical_variable}))
        normalized_constraints, canonical_constraints = _explicit_parameter_constraints(
            constraints,
            free_parameters,
            replacements,
        )
        key = (canonical_expression, tuple(sorted(canonical_constraints)))
        candidates.append(
            (
                key,
                normalized,
                [symbol.name for symbol in canonical_parameters],
                normalized_constraints,
                canonical_constraints,
            )
        )
    key, normalized, names, normalized_constraints, canonical_constraints = min(
        candidates, key=lambda item: item[0]
    )
    return normalized, key[0], names, normalized_constraints, canonical_constraints


def _collapse_exact_parameter_equalities(
    expression: sp.Expr,
    *,
    parameters: list[sp.Symbol],
    constraints: list[str],
) -> tuple[sp.Expr, list[sp.Symbol], list[str]]:
    """Substitute fixed parameters before identity, execution, and side-condition checks.

    ``g(x)=2*x**3+c*x**2, c=0`` denotes the same family as ``g(x)=2*x**3``.
    Retaining the syntactic parameter would duplicate semantic candidates and would also make a
    symbolic residual look nonzero before the equality was applied.
    """

    if not constraints:
        return expression, parameters, constraints
    parsed = _parse_simple_parameter_constraints(
        constraints,
        allowed_names={parameter.name for parameter in parameters},
    )
    _validate_simple_constraint_system(parsed)
    fixed_values = _fixed_values_from_simple_constraints(parsed)
    if not fixed_values:
        return expression, parameters, constraints

    substitutions = {
        parameter: fixed_values[parameter.name]
        for parameter in parameters
        if parameter.name in fixed_values
    }
    collapsed = sp.expand(expression.subs(substitutions))
    remaining_parameters = [
        parameter for parameter in parameters if parameter.name not in fixed_values
    ]
    remaining_constraints = [
        f"{name} {operator} {sp.sstr(value)}"
        for name, operator, value in parsed
        if name not in fixed_values
    ]
    return collapsed, remaining_parameters, remaining_constraints


def _fixed_values_from_simple_constraints(
    constraints: list[tuple[str, str, sp.Rational]],
) -> dict[str, sp.Rational]:
    by_name: dict[str, list[tuple[str, sp.Rational]]] = {}
    for name, operator, value in constraints:
        by_name.setdefault(name, []).append((operator, value))
    fixed: dict[str, sp.Rational] = {}
    for name, items in by_name.items():
        exact = [value for operator, value in items if operator == "="]
        if exact:
            fixed[name] = exact[0]
            continue
        lower: tuple[sp.Rational, bool] | None = None
        upper: tuple[sp.Rational, bool] | None = None
        for operator, value in items:
            if operator in {">", ">="}:
                lower = _stronger_lower(lower, (value, operator == ">"))
            elif operator in {"<", "<="}:
                upper = _stronger_upper(upper, (value, operator == "<"))
        if (
            lower is not None
            and upper is not None
            and lower[0] == upper[0]
            and not lower[1]
            and not upper[1]
        ):
            fixed[name] = lower[0]
    return fixed


def _parse_simple_parameter_constraints(
    constraints: list[str],
    *,
    allowed_names: set[str],
) -> list[tuple[str, str, sp.Rational]]:
    relation_pattern = re.compile(
        r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*(==|=|!=|≠|>=|<=|>|<)\s*"
        r"(-?\d+(?:/\d+|\.\d+)?)\s*$"
    )
    parsed: list[tuple[str, str, sp.Rational]] = []
    for raw in constraints:
        match = relation_pattern.fullmatch(raw.replace("−", "-"))
        if match is None:
            raise TypedCandidateParseError(
                "unsupported_structured_constraint",
                f"Unsupported structured parameter constraint: {raw!r}.",
            )
        name, operator, raw_value = match.groups()
        if name not in allowed_names:
            raise TypedCandidateParseError(
                "constraint_unknown_parameter",
                f"Constraint references undeclared parameter {name!r}.",
            )
        if operator == "==":
            operator = "="
        if operator == "≠":
            operator = "!="
        try:
            value = sp.Rational(raw_value)
        except Exception as exc:
            raise TypedCandidateParseError(
                "invalid_constraint_value",
                f"Invalid numeric value in parameter constraint {raw!r}.",
            ) from exc
        parsed.append((name, operator, value))
    return parsed


def _explicit_parameter_constraints(
    constraints: list[str],
    original_parameters: list[sp.Symbol],
    replacements: Mapping[sp.Symbol, sp.Symbol],
) -> tuple[list[str], list[str]]:
    names = {symbol.name: symbol for symbol in original_parameters}
    parsed = _parse_simple_parameter_constraints(
        constraints,
        allowed_names=set(names),
    )
    _validate_simple_constraint_system(parsed)
    constructors = {"=": "Eq", "!=": "Ne", ">": "Gt", "<": "Lt", ">=": "Ge", "<=": "Le"}
    normalized: list[str] = []
    canonical: list[str] = []
    for name, operator, value in parsed:
        replacement = replacements[names[name]].name
        value_text = sp.sstr(value)
        normalized.append(f"{replacement} {operator} {value_text}")
        canonical.append(f"{constructors[operator]}({replacement}, {value_text})")
    return sorted(set(normalized)), sorted(set(canonical))


def _validate_simple_constraint_system(
    constraints: list[tuple[str, str, sp.Rational]],
) -> None:
    by_name: dict[str, list[tuple[str, sp.Rational]]] = {}
    for name, operator, value in constraints:
        by_name.setdefault(name, []).append((operator, value))
    for name, items in by_name.items():
        equal_values = {value for operator, value in items if operator == "="}
        if len(equal_values) > 1:
            raise TypedCandidateParseError(
                "unsatisfiable_parameter_constraints",
                f"Parameter {name!r} is constrained to different exact values.",
            )
        if equal_values:
            value = next(iter(equal_values))
            if not all(_simple_relation_holds(value, operator, bound) for operator, bound in items):
                raise TypedCandidateParseError(
                    "unsatisfiable_parameter_constraints",
                    f"Parameter constraints for {name!r} are contradictory.",
                )
            continue
        lower: tuple[sp.Rational, bool] | None = None
        upper: tuple[sp.Rational, bool] | None = None
        for operator, bound in items:
            if operator in {">", ">="}:
                strict = operator == ">"
                if lower is None or bound > lower[0] or (bound == lower[0] and strict and not lower[1]):
                    lower = (bound, strict)
            elif operator in {"<", "<="}:
                strict = operator == "<"
                if upper is None or bound < upper[0] or (bound == upper[0] and strict and not upper[1]):
                    upper = (bound, strict)
        if lower is not None and upper is not None:
            if lower[0] > upper[0] or (lower[0] == upper[0] and (lower[1] or upper[1])):
                raise TypedCandidateParseError(
                    "unsatisfiable_parameter_constraints",
                    f"Parameter constraints for {name!r} have an empty interval.",
                )


def _simple_relation_holds(
    value: sp.Rational, operator: str, bound: sp.Rational
) -> bool:
    return {
        "=": value == bound,
        "!=": value != bound,
        ">": value > bound,
        "<": value < bound,
        ">=": value >= bound,
        "<=": value <= bound,
    }[operator]


def typed_candidate_source_digest(
    *,
    task_kind: ProblemTaskKind,
    candidate_answer: str | None,
    candidate_kind: str | None,
    structured_data: Mapping[str, Any] | None,
    fallback_claim: str,
) -> str:
    structured_payload = dict(structured_data or {})
    # A structured candidate is the authoritative object.  Its surrounding prose claim is
    # provenance and may be reworded or merged without changing mathematical identity.  Legacy
    # text candidates still include the fallback claim because it may participate in parsing.
    has_authoritative_structured_candidate = isinstance(
        structured_payload.get("candidate"),
        Mapping,
    )
    payload = {
        "task_kind": task_kind.value,
        "candidate_answer": (candidate_answer or "").strip(),
        "candidate_kind": (candidate_kind or "").strip(),
        "structured_data": _json_safe(structured_payload),
        "fallback_claim": "" if has_authoritative_structured_candidate else fallback_claim.strip(),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def typed_candidate_integrity_digest(candidate: TypedCandidate) -> str:
    """Bind the admitted derived object, not only the prose/structured source fields.

    ``source_digest`` proves that the surrounding hypothesis fields have not changed.  It does
    not, by itself, detect mutation of the stored ``typed_candidate`` payload.  This second digest
    closes that gap and protects identity, routing, evidence ownership, and execution from stale or
    tampered derived metadata.
    """

    raw = json.dumps(
        candidate.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def safe_parse_typed_expression(
    raw: str,
    *,
    preferred_variable: str | None = None,
) -> sp.Expr:
    """Public safe parser for already-admitted candidate/witness expressions.

    Downstream reasoning modules must reuse the same bounded grammar as typed admission rather
    than calling unrestricted ``sympify`` on strings carried in experiment metadata.
    """

    return _safe_sympify(raw, preferred_variable=preferred_variable)


def typed_candidate_from_metadata(
    metadata: Mapping[str, Any],
    *,
    candidate_answer: str | None,
    candidate_kind: str | None,
    fallback_claim: str,
) -> TypedCandidate | None:
    raw = metadata.get("typed_candidate")
    if not isinstance(raw, Mapping):
        return None
    try:
        typed = TypedCandidate.model_validate(dict(raw))
    except Exception:
        return None
    structured = metadata.get("structured_candidate")
    structured_mapping = structured if isinstance(structured, Mapping) else {}
    expected_digest = typed_candidate_source_digest(
        task_kind=typed.task_kind,
        candidate_answer=candidate_answer,
        candidate_kind=candidate_kind,
        structured_data=structured_mapping,
        fallback_claim=fallback_claim,
    )
    if typed.source_digest != expected_digest:
        return None

    stored_integrity_digest = metadata.get("typed_candidate_integrity_digest")
    if isinstance(stored_integrity_digest, str):
        if stored_integrity_digest != typed_candidate_integrity_digest(typed):
            return None
    else:
        # Backward-compatible validation for pre-v0.11.9 serialized state.  Re-materialize the
        # candidate from the immutable source fields and compare every semantic/executable field.
        # ``parse_diagnostics`` is provenance-only and may differ between legacy text and the
        # structured production path.
        try:
            reconstructed = TypedCandidateParser().parse_fields(
                task_kind=typed.task_kind,
                candidate_answer=candidate_answer,
                candidate_kind=candidate_kind,
                structured_data=structured_mapping,
                fallback_claim=fallback_claim,
            )
        except Exception:
            return None
        if _typed_candidate_integrity_payload(typed) != _typed_candidate_integrity_payload(
            reconstructed
        ):
            return None
    return typed


def parse_typed_candidate_from_hypothesis_fields(
    *,
    metadata: Mapping[str, Any],
    candidate_answer: str | None,
    candidate_kind: str | None,
    fallback_claim: str,
) -> TypedCandidate:
    existing = typed_candidate_from_metadata(
        metadata,
        candidate_answer=candidate_answer,
        candidate_kind=candidate_kind,
        fallback_claim=fallback_claim,
    )
    if existing is not None:
        return existing
    raw_kind = metadata.get("problem_task_kind", ProblemTaskKind.UNKNOWN.value)
    try:
        task_kind = ProblemTaskKind(str(raw_kind))
    except ValueError:
        task_kind = ProblemTaskKind.UNKNOWN
    structured = metadata.get("structured_candidate")
    structured_mapping = structured if isinstance(structured, Mapping) else {}
    return TypedCandidateParser().parse_fields(
        task_kind=task_kind,
        candidate_answer=candidate_answer,
        candidate_kind=candidate_kind,
        structured_data=structured_mapping,
        fallback_claim=fallback_claim,
    )


def parameter_assignments(
    family: TypedFunctionFamily,
    sample_values: tuple[int | sp.Rational, ...] = (-3, 0, 5),
    *,
    max_values_per_parameter: int = 5,
    max_assignments: int = 32,
) -> list[dict[str, sp.Rational]]:
    """Construct exact, constraint-aware parameter samples.

    The structured constraint grammar is deliberately unary and numeric.  Sampling only a fixed
    grid such as ``(-3, 0, 5)`` is therefore unnecessary and unsound: a valid family constrained
    by ``c = 1/2`` or ``c > 100`` would be misclassified as non-executable.  This routine derives
    witnesses from exact equalities and interval boundaries, filters them with the admitted
    canonical constraints, and caps the Cartesian product deterministically.
    """

    if not family.parameters:
        return [{}]
    if max_values_per_parameter < 1 or max_assignments < 1:
        raise ValueError("Parameter sampling limits must be positive.")

    symbols = {name: sp.Symbol(name, real=True) for name in family.parameters}
    relations_by_parameter: dict[str, list[Relational]] = {
        name: [] for name in family.parameters
    }
    try:
        for raw in family.canonical_constraints:
            relation = sp.sympify(raw, locals=symbols)
            free_names = {symbol.name for symbol in relation.free_symbols}
            if len(free_names) != 1:
                raise ValueError(f"Constraint is not unary: {raw!r}.")
            name = next(iter(free_names))
            if name not in relations_by_parameter or not isinstance(relation, Relational):
                raise ValueError(f"Unsupported parameter constraint: {raw!r}.")
            relations_by_parameter[name].append(relation)
    except Exception:
        # Admission should already have validated the constraint grammar.  Fail closed if stored
        # metadata is corrupt rather than silently sampling an unconstrained family.
        return []

    values_by_parameter: list[list[sp.Rational]] = []
    for name in family.parameters:
        candidates = _constraint_aware_values(
            symbols[name],
            relations_by_parameter[name],
            sample_values=sample_values,
            maximum=max_values_per_parameter,
        )
        if not candidates:
            return []
        values_by_parameter.append(candidates)

    assignments: list[dict[str, sp.Rational]] = []
    for values in product(*values_by_parameter):
        assignment = dict(zip(family.parameters, values, strict=True))
        if _constraints_hold(family.canonical_constraints, assignment):
            assignments.append(assignment)
            if len(assignments) >= max_assignments:
                break
    return assignments


def parameter_assignment_satisfies(
    family: TypedFunctionFamily,
    assignment: Mapping[str, int | str | sp.Expr],
) -> bool:
    """Validate one exact assignment against an admitted family's unary constraints."""

    if set(assignment) != set(family.parameters):
        return False
    normalized: dict[str, sp.Expr] = {}
    try:
        for name, value in assignment.items():
            if isinstance(value, str):
                if re.fullmatch(r"-?\d+(?:/\d+|\.\d+)?", value.strip()) is None:
                    return False
                parsed = sp.Rational(value)
            elif isinstance(value, sp.Expr):
                parsed = value
            else:
                parsed = sp.Rational(value)
            if parsed.free_symbols or parsed.is_real is False:
                return False
            normalized[name] = parsed
    except Exception:
        return False
    try:
        constraints = _parse_simple_parameter_constraints(
            family.parameter_constraints,
            allowed_names=set(family.parameters),
        )
    except Exception:
        return False
    for name, operator, bound in constraints:
        value = normalized[name]
        relation = {
            "=": sp.Eq(value, bound),
            "!=": sp.Ne(value, bound),
            ">": sp.Gt(value, bound),
            "<": sp.Lt(value, bound),
            ">=": sp.Ge(value, bound),
            "<=": sp.Le(value, bound),
        }[operator]
        if sp.simplify(relation) not in {sp.true, True}:
            return False
    return True


def _constraint_aware_values(
    symbol: sp.Symbol,
    relations: list[Relational],
    *,
    sample_values: tuple[int | sp.Rational, ...],
    maximum: int,
) -> list[sp.Rational]:
    exact: sp.Rational | None = None
    lower: tuple[sp.Rational, bool] | None = None
    upper: tuple[sp.Rational, bool] | None = None
    excluded: set[sp.Rational] = set()

    for relation in relations:
        lhs, rhs = relation.lhs, relation.rhs
        if lhs == symbol and rhs.is_Rational:
            bound = sp.Rational(rhs)
            orientation = 1
        elif rhs == symbol and lhs.is_Rational:
            bound = sp.Rational(lhs)
            orientation = -1
        else:
            return []

        if isinstance(relation, sp.Equality):
            exact = bound
        elif isinstance(relation, sp.Unequality):
            excluded.add(bound)
        elif isinstance(relation, (sp.StrictGreaterThan, sp.GreaterThan)):
            strict = isinstance(relation, sp.StrictGreaterThan)
            if orientation == 1:
                lower = _stronger_lower(lower, (bound, strict))
            else:
                upper = _stronger_upper(upper, (bound, strict))
        elif isinstance(relation, (sp.StrictLessThan, sp.LessThan)):
            strict = isinstance(relation, sp.StrictLessThan)
            if orientation == 1:
                upper = _stronger_upper(upper, (bound, strict))
            else:
                lower = _stronger_lower(lower, (bound, strict))
        else:
            return []

    if exact is not None:
        ordered = [exact]
    else:
        ordered = [sp.Rational(value) for value in sample_values]
        if lower is not None and not lower[1]:
            ordered.append(lower[0])
        if upper is not None and not upper[1]:
            ordered.append(upper[0])

        search_count = max(maximum + len(excluded) + 4, 8)
        if lower is not None and upper is not None and lower[0] < upper[0]:
            width = upper[0] - lower[0]
            ordered.extend(
                lower[0] + width * sp.Rational(index, search_count + 1)
                for index in range(1, search_count + 1)
            )
        elif lower is not None:
            ordered.extend(lower[0] + index for index in range(1, search_count + 1))
        elif upper is not None:
            ordered.extend(upper[0] - index for index in range(1, search_count + 1))
        else:
            for index in range(1, search_count + 1):
                ordered.extend((sp.Rational(index), sp.Rational(-index)))
        for value in sorted(excluded):
            ordered.extend((value - 1, value + 1))

    result: list[sp.Rational] = []
    for value in ordered:
        rational = sp.Rational(value)
        if rational in result:
            continue
        assignment = {symbol.name: rational}
        if _relations_hold(relations, assignment):
            result.append(rational)
            if len(result) >= maximum:
                break
    return result


def _stronger_lower(
    current: tuple[sp.Rational, bool] | None,
    candidate: tuple[sp.Rational, bool],
) -> tuple[sp.Rational, bool]:
    if current is None or candidate[0] > current[0]:
        return candidate
    if candidate[0] == current[0]:
        return candidate[0], current[1] or candidate[1]
    return current


def _stronger_upper(
    current: tuple[sp.Rational, bool] | None,
    candidate: tuple[sp.Rational, bool],
) -> tuple[sp.Rational, bool]:
    if current is None or candidate[0] < current[0]:
        return candidate
    if candidate[0] == current[0]:
        return candidate[0], current[1] or candidate[1]
    return current


def _relations_hold(
    relations: list[Relational],
    assignment: Mapping[str, sp.Rational],
) -> bool:
    substitutions = {sp.Symbol(name, real=True): value for name, value in assignment.items()}
    for relation in relations:
        try:
            evaluated = sp.simplify(relation.subs(substitutions))
            if evaluated not in {sp.true, True}:
                return False
        except Exception:
            return False
    return True


def _constraints_hold(
    constraints: list[str],
    assignment: Mapping[str, int | sp.Rational],
) -> bool:
    locals_map = {name: sp.Rational(value) for name, value in assignment.items()}
    for raw in constraints:
        try:
            relation = sp.sympify(raw, locals=locals_map)
            if relation not in {sp.true, True}:
                return False
        except Exception:
            return False
    return True


def _parse_integer_set(answer: str, structured: Mapping[str, Any]) -> list[int] | None:
    values = structured.get("candidate_values")
    if isinstance(values, list) and all(
        isinstance(value, int) and not isinstance(value, bool) for value in values
    ):
        return sorted(set(int(value) for value in values))

    compact = answer.strip()
    brace = re.search(r"\{\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\}", compact)
    if brace:
        return sorted({int(value) for value in re.findall(r"-?\d+", brace.group(1))})
    if re.fullmatch(r"\s*-?\d+\s*", compact):
        return [int(compact)]
    assignment = re.fullmatch(
        r"\s*(?:[A-Za-z][A-Za-z0-9_]*\s*=\s*)?(-?\d+)\s*\.?\s*",
        compact,
    )
    if assignment:
        return [int(assignment.group(1))]
    exact_assignment = re.search(
        r"\b(?:exactly|only|iff|if\s+and\s+only\s+if)\b[^\d-]*"
        r"[A-Za-z][A-Za-z0-9_]*\s*=\s*(-?\d+)\b",
        compact,
        flags=re.IGNORECASE,
    )
    if exact_assignment and len(re.findall(r"-?\d+", compact)) == 1:
        return [int(exact_assignment.group(1))]
    return None


def _extract_formula(answer: str, structured: Mapping[str, Any]) -> str:
    value = structured.get("formula")
    text = str(value).strip() if isinstance(value, str) else answer.strip()
    if not text:
        raise TypedCandidateParseError("missing_formula", "No optimization formula was supplied.")
    if "=" in text:
        text = text.split("=", 1)[1].strip()
    text = re.sub(r"^.*?\b(?:is|equals)\b\s*", "", text, flags=re.IGNORECASE)
    return text.strip().rstrip(".")


def _parse_formula(raw: str) -> tuple[str, str, list[str]]:
    expression = _safe_sympify(raw)
    free = sorted(expression.free_symbols, key=lambda symbol: symbol.name)
    replacements = {
        symbol: sp.Symbol(f"v{index}", real=True)
        for index, symbol in enumerate(free)
    }
    canonical_expression = sp.expand(expression.xreplace(replacements))
    return sp.sstr(expression), sp.srepr(canonical_expression), [symbol.name for symbol in free]


def _parse_function_families(
    answer: str,
    structured: Mapping[str, Any],
) -> list[TypedFunctionFamily]:
    segments: list[tuple[str, str, str, str]] = []
    raw_families = structured.get("families")
    if isinstance(raw_families, list):
        for raw in raw_families:
            if not isinstance(raw, str) or not raw.strip():
                continue
            parsed_segments = _family_segments_from_answer(raw)
            if parsed_segments:
                segments.extend(parsed_segments)
            else:
                segments.append(("g", "x", raw.strip(), raw))
    if not segments:
        segments.extend(_family_segments_from_answer(answer))
    if not segments:
        return []

    function_names = {function_name.lower() for function_name, _, _, _ in segments}
    if len(function_names) != 1:
        raise TypedCandidateParseError(
            "mixed_function_names",
            "A function-family candidate must describe one target function consistently.",
        )

    families: list[TypedFunctionFamily] = []
    seen: set[str] = set()
    for function_name, variable, raw_rhs, qualifier_text in segments:
        expression_text = _extract_parseable_expression(raw_rhs)
        expression = _safe_sympify(expression_text, preferred_variable=variable)
        _validate_supported_total_real_expression(expression)
        variable_symbol = next(
            (symbol for symbol in expression.free_symbols if symbol.name == variable),
            sp.Symbol(variable, real=True),
        )
        free_parameters = sorted(
            (symbol for symbol in expression.free_symbols if symbol.name != variable),
            key=lambda symbol: symbol.name,
        )
        if len(free_parameters) > _MAX_FREE_PARAMETERS:
            raise TypedCandidateParseError(
                "too_many_function_parameters",
                f"At most {_MAX_FREE_PARAMETERS} free family parameters are supported.",
            )

        (
            normalized_expression,
            canonical_expression,
            parameter_names,
            constraints,
            canonical_constraints,
        ) = _canonicalize_function_family(
            expression,
            variable_symbol=variable_symbol,
            free_parameters=free_parameters,
            qualifier_text=qualifier_text,
        )

        degree: int | None
        try:
            degree = int(sp.Poly(normalized_expression, variable_symbol).degree())
        except Exception:
            degree = None
        if degree == 0:
            family_kind = "constant"
        elif degree == 1:
            family_kind = "affine"
        elif degree is not None:
            family_kind = "polynomial"
        else:
            family_kind = "non_polynomial"
        family = TypedFunctionFamily(
            function_name=function_name.lower(),
            variable=variable,
            raw_expression=expression_text,
            expression=sp.sstr(normalized_expression),
            canonical_expression=canonical_expression,
            parameters=parameter_names,
            parameter_constraints=constraints,
            canonical_constraints=canonical_constraints,
            polynomial_degree=degree,
            family_kind=family_kind,
        )
        fingerprint = json.dumps(
            {
                "expression": family.canonical_expression,
                "constraints": sorted(family.canonical_constraints),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        if fingerprint not in seen:
            seen.add(fingerprint)
            families.append(family)
    return sorted(
        families,
        key=lambda family: (
            family.canonical_expression,
            tuple(sorted(family.canonical_constraints)),
        ),
    )


def _canonicalize_function_family(
    expression: sp.Expr,
    *,
    variable_symbol: sp.Symbol,
    free_parameters: list[sp.Symbol],
    qualifier_text: str,
) -> tuple[sp.Expr, str, list[str], list[str], list[str]]:
    """Alpha-normalize the independent variable and arbitrarily named parameters.

    Parameter names carry no mathematical meaning. For the small family schemas accepted by the
    agent, enumerate parameter bijections and choose the lexicographically minimal joint
    expression/constraint representation. This makes ``a*x+b`` and ``c+d*t`` identical without
    conflating candidates whose parameter constraints differ.
    """

    _validate_parameter_qualifiers(qualifier_text, free_parameters)
    canonical_variable = sp.Symbol("v0", real=True)
    if not free_parameters:
        normalized = sp.expand(expression)
        canonical = sp.srepr(normalized.xreplace({variable_symbol: canonical_variable}))
        return normalized, canonical, [], [], []

    canonical_parameters = [
        sp.Symbol(f"p{index}", real=True)
        for index in range(len(free_parameters))
    ]
    candidates: list[
        tuple[
            tuple[str, tuple[str, ...]],
            sp.Expr,
            list[str],
            list[str],
            list[str],
        ]
    ] = []
    for ordering in permutations(free_parameters):
        replacements = dict(zip(ordering, canonical_parameters, strict=True))
        normalized = sp.expand(expression.xreplace(replacements))
        canonical_expression = sp.srepr(
            normalized.xreplace({variable_symbol: canonical_variable})
        )
        raw_constraints, canonical_constraints = _parameter_constraints(
            qualifier_text,
            free_parameters,
            replacements,
        )
        key = (canonical_expression, tuple(sorted(canonical_constraints)))
        candidates.append(
            (
                key,
                normalized,
                [symbol.name for symbol in canonical_parameters],
                raw_constraints,
                canonical_constraints,
            )
        )
    key, normalized, names, raw_constraints, canonical_constraints = min(
        candidates,
        key=lambda item: item[0],
    )
    return normalized, key[0], names, raw_constraints, canonical_constraints

def _family_segments_from_answer(answer: str) -> list[tuple[str, str, str, str]]:
    marker = re.compile(
        r"\b(?P<function>[A-Za-z][A-Za-z0-9_]*)\s*\(\s*"
        r"(?P<variable>[A-Za-z][A-Za-z0-9_]*)\s*\)\s*=",
        re.IGNORECASE,
    )
    matches = list(marker.finditer(answer))
    segments: list[tuple[str, str, str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(answer)
        rhs = answer[match.end() : end]
        rhs = re.sub(r"(?:\bor\b|\band\b|;|,)\s*$", "", rhs, flags=re.IGNORECASE)
        if rhs.strip():
            segments.append(
                (
                    match.group("function").lower(),
                    match.group("variable"),
                    rhs.strip(),
                    rhs,
                )
            )
    return segments


def _extract_parseable_expression(raw_rhs: str) -> str:
    text = raw_rhs.strip().rstrip(".;,")
    text = re.sub(r"\s+(?:or|and|или)\s*$", "", text, flags=re.IGNORECASE)
    candidates: list[str] = [text]
    split_patterns = [
        r",\s*(?:for\s+arbitrary|for\s+all|for\s+(?:any\s+)?real|where|with)\b",
        r"\s+for\s+all\b",
        r"\s+for\s+(?:any\s+|arbitrary\s+)?real\b",
        r"\s+where\b",
        r"\s+with\b",
        r"\s+for\s+arbitrary\b",
        r"\s+\((?=[^)]*(?:constant|real|∈|≠|!=|\\ne|parameter))",
        r",\s*[A-Za-z][A-Za-z0-9_]*\s*(?:(?:!=|≠|>=|<=|>|<|=|∈)\s*|(?:in|is)\b)",
    ]
    for pattern in split_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            candidates.append(text[: match.start()].strip())
    # Prefer the longest valid prefix after removing obvious qualifier prose.
    valid: list[tuple[int, str]] = []
    for candidate in candidates:
        candidate = candidate.strip().rstrip(".;,")
        if not candidate:
            continue
        try:
            _safe_sympify(candidate)
        except TypedCandidateParseError:
            continue
        valid.append((len(candidate), candidate))
    if not valid:
        raise TypedCandidateParseError(
            "invalid_function_expression",
            f"Could not parse function expression from {raw_rhs!r}.",
        )
    return max(valid, key=lambda item: item[0])[1]


def _parameter_constraints(
    text: str,
    original_parameters: list[sp.Symbol],
    replacements: Mapping[sp.Symbol, sp.Symbol],
) -> tuple[list[str], list[str]]:
    raw_constraints: list[str] = []
    canonical: list[str] = []
    normalized_text = text.replace("−", "-").replace("\\ne", "≠")
    for original in original_parameters:
        name = re.escape(original.name)
        replacement = replacements[original]
        nonzero_patterns = [
            rf"\b{name}\b\s*(?:≠|!=)\s*0",
            rf"\b{name}\b\s+(?:is\s+)?non[- ]?zero\b",
            rf"non[- ]?zero(?:\s+real)?\s+\b{name}\b",
            rf"\b{name}\b\s*(?:∈|in)\s*(?:ℝ|R|\\mathbb\{{R\}})\s*\\?\s*\{{\s*0\s*\}}",
        ]
        if any(re.search(pattern, normalized_text, flags=re.IGNORECASE) for pattern in nonzero_patterns):
            raw_constraints.append(f"{replacement.name} != 0")
            canonical.append(f"Ne({replacement.name}, 0)")
        word_constraints = [
            (rf"\b{name}\b\s+(?:is\s+)?positive\b", ">", "Gt"),
            (rf"\b{name}\b\s+(?:is\s+)?negative\b", "<", "Lt"),
            (rf"\b{name}\b\s+(?:is\s+)?non[- ]?negative\b", ">=", "Ge"),
            (rf"\b{name}\b\s+(?:is\s+)?non[- ]?positive\b", "<=", "Le"),
        ]
        for pattern, operator, constructor in word_constraints:
            if re.search(pattern, normalized_text, flags=re.IGNORECASE):
                raw_constraints.append(f"{replacement.name} {operator} 0")
                canonical.append(f"{constructor}({replacement.name}, 0)")
        comparisons = [
            (r">=", "Ge"),
            (r"<=", "Le"),
            (r"!=", "Ne"),
            (r"≠", "Ne"),
            (r">", "Gt"),
            (r"<", "Lt"),
            (r"(?<![<>!])=(?!=)", "Eq"),
        ]
        for operator, constructor in comparisons:
            match = re.search(
                rf"\b{name}\b\s*{operator}\s*(-?\d+(?:\.\d+)?)",
                normalized_text,
            )
            if match:
                value = match.group(1)
                raw_constraints.append(f"{replacement.name} {operator} {value}")
                canonical.append(f"{constructor}({replacement.name}, {value})")
    return sorted(set(raw_constraints)), sorted(set(canonical))


def _validate_parameter_qualifiers(
    qualifier_text: str,
    parameters: list[sp.Symbol],
) -> None:
    """Reject restrictions that the typed constraint grammar would otherwise drop silently."""

    normalized = qualifier_text.replace("−", "-").replace("\\ne", "≠")
    unsupported_domains = (
        "integer",
        "integers",
        "natural",
        "rational",
        "irrational",
        "complex",
        "whole number",
    )
    for parameter in parameters:
        name = re.escape(parameter.name)
        if re.search(
            rf"(?:\b{name}\b.{{0,24}}|.{{0,24}}\b{name}\b)"
            rf"(?:{'|'.join(re.escape(item) for item in unsupported_domains)})",
            normalized,
            flags=re.IGNORECASE,
        ):
            raise TypedCandidateParseError(
                "unsupported_parameter_domain",
                f"Unsupported domain restriction for parameter {parameter.name!r}.",
            )
        membership_matches = list(
            re.finditer(
                rf"\b{name}\b\s*(?:∈|in)\s*([^,;)\s]+)",
                normalized,
                flags=re.IGNORECASE,
            )
        )
        for membership in membership_matches:
            target = membership.group(1).strip()
            if target.startswith(("(", "[")):
                raise TypedCandidateParseError(
                    "unsupported_parameter_interval",
                    f"Interval restrictions for parameter {parameter.name!r} are not yet typed.",
                )
            if not re.fullmatch(
                r"(?:ℝ|R|\\mathbb\{R\})(?:\\?\{0\})?",
                target,
                flags=re.IGNORECASE,
            ):
                raise TypedCandidateParseError(
                    "unsupported_parameter_membership",
                    f"Unsupported membership restriction for parameter {parameter.name!r}.",
                )


def _safe_sympify(raw: str, preferred_variable: str | None = None) -> sp.Expr:
    prepared = _prepare_expression(raw)
    if len(prepared) > _MAX_EXPRESSION_CHARS:
        raise TypedCandidateParseError(
            "expression_too_long",
            f"Expression exceeds the {_MAX_EXPRESSION_CHARS}-character admission limit.",
        )
    if any(
        len(literal.lstrip("+-")) > _MAX_INTEGER_LITERAL_DIGITS
        for literal in re.findall(r"(?<![A-Za-z_])[+-]?\d+", prepared)
    ):
        raise TypedCandidateParseError(
            "integer_literal_too_large",
            "An integer literal exceeds the admission digit limit.",
        )
    if not prepared:
        raise TypedCandidateParseError("empty_expression", "Expression is empty after normalization.")
    if any(token in prepared for token in ("__", "[", "]", "{", "}", "'", '"', ":")):
        raise TypedCandidateParseError(
            "unsafe_expression_syntax",
            f"Unsupported syntax in expression {raw!r}.",
        )
    if re.search(r"[^A-Za-z0-9_+\-*/^().,\s]", prepared):
        raise TypedCandidateParseError(
            "unsafe_expression_characters",
            f"Unsupported characters in expression {raw!r}.",
        )
    identifiers = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", prepared))
    called_identifiers = set(
        re.findall(r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(", prepared)
    )
    unknown_calls = sorted(called_identifiers - set(_ALLOWED_FUNCTIONS))
    if unknown_calls:
        raise TypedCandidateParseError(
            "unsupported_function_call",
            "Unsupported function calls: " + ", ".join(unknown_calls),
        )
    locals_map: dict[str, Any] = dict(_ALLOWED_FUNCTIONS)
    for identifier in identifiers:
        if identifier in locals_map:
            continue
        locals_map[identifier] = sp.Symbol(identifier, real=True)
    if preferred_variable and preferred_variable not in locals_map:
        locals_map[preferred_variable] = sp.Symbol(preferred_variable, real=True)
    try:
        expression = parse_expr(
            prepared,
            local_dict=locals_map,
            global_dict={
                "Integer": sp.Integer,
                "Float": sp.Float,
                "Rational": sp.Rational,
                "Symbol": sp.Symbol,
            },
            transformations=_PARSER_TRANSFORMATIONS,
            evaluate=True,
        )
    except Exception as exc:
        raise TypedCandidateParseError(
            "sympy_parse_failed",
            f"Could not parse expression {raw!r}.",
        ) from exc
    if not isinstance(expression, sp.Expr):
        raise TypedCandidateParseError(
            "non_expression_candidate",
            f"Parsed value {raw!r} is not a scalar mathematical expression.",
        )
    if len(expression.free_symbols) > _MAX_FREE_PARAMETERS + 1:
        raise TypedCandidateParseError(
            "too_many_free_symbols",
            "The candidate contains too many independent symbols for bounded validation.",
        )
    if int(sp.count_ops(expression, visual=False)) > _MAX_EXPRESSION_OPERATIONS:
        raise TypedCandidateParseError(
            "expression_too_complex",
            f"Expression exceeds the {_MAX_EXPRESSION_OPERATIONS}-operation admission limit.",
        )
    for power in expression.atoms(sp.Pow):
        exponent = power.exp
        if exponent.is_Integer and abs(int(exponent)) > _MAX_INTEGER_EXPONENT:
            raise TypedCandidateParseError(
                "exponent_too_large",
                f"Integer exponents must not exceed {_MAX_INTEGER_EXPONENT} in magnitude.",
            )
    return expression


def _prepare_expression(text: str) -> str:
    prepared = text.strip().replace("−", "-")
    prepared = prepared.replace("²", "**2").replace("³", "**3")
    prepared = prepared.replace("^", "**")
    prepared = prepared.replace("⌊", "floor(").replace("⌋", ")")
    prepared = re.sub(r"\\lfloor\s*", "floor(", prepared)
    prepared = re.sub(r"\s*\\rfloor", ")", prepared)
    prepared = re.sub(
        r"log\s*_\s*2\s*\(([^()]+)\)",
        r"log(\1,2)",
        prepared,
        flags=re.IGNORECASE,
    )
    prepared = re.sub(r"\blog_2\s*\(([^()]+)\)", r"log(\1,2)", prepared)
    return prepared.replace("\\", "")


def _project_structured_data(structured: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): _json_safe(value)
        for key, value in sorted(structured.items(), key=lambda pair: str(pair[0]))
        if str(key) not in _TRANSIENT_STRUCTURED_KEYS
    }


def _typed_candidate_integrity_payload(candidate: TypedCandidate) -> dict[str, Any]:
    payload = candidate.model_dump(mode="json")
    payload.pop("parse_diagnostics", None)
    return payload


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _normalize_text(text: str) -> str:
    normalized = text.lower().replace("\\", " ").replace("−", "-")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip().rstrip(".?")
