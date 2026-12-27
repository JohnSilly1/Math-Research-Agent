from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import sympy as sp

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    SideConditionSemantics,
    TypedCandidate,
    TypedCandidateRepresentation,
    TypedFunctionFamily,
    VerificationLevel,
)

from math_research_agent.research.synthesis_adapter import (
    CYCLIC_FUNCTIONAL_EQUATION_ADAPTER,
    FLOOR_SUM_ADAPTER,
    GENERIC_UNIVARIATE_POLYNOMIAL_ADAPTER,
    PERMUTATION_MINIMUM_ADAPTER,
    synthesis_adapter_for_hypothesis,
)
from math_research_agent.research.typed_candidate import (
    parameter_assignments,
    typed_candidate_from_metadata,
)


def falsify_answer_candidate(hypothesis: Hypothesis) -> ExperimentResult:
    adapter = synthesis_adapter_for_hypothesis(hypothesis)
    if adapter == FLOOR_SUM_ADAPTER:
        return _falsify_floor_sum(hypothesis)
    if adapter == PERMUTATION_MINIMUM_ADAPTER:
        return _falsify_permutation_minimum(hypothesis)
    if adapter == CYCLIC_FUNCTIONAL_EQUATION_ADAPTER:
        return _falsify_functional_families(hypothesis)
    return _unsupported(
        hypothesis,
        "candidate_falsification",
        "No deterministic bounded candidate adapter matches this synthesis task.",
    )


def symbolically_check_answer_candidate(hypothesis: Hypothesis) -> ExperimentResult:
    adapter = synthesis_adapter_for_hypothesis(hypothesis)
    if adapter == FLOOR_SUM_ADAPTER:
        return _symbolic_floor_sum_sufficiency(hypothesis)
    if adapter == CYCLIC_FUNCTIONAL_EQUATION_ADAPTER:
        return _symbolic_functional_families(hypothesis)
    if adapter == GENERIC_UNIVARIATE_POLYNOMIAL_ADAPTER:
        return _symbolic_univariate_polynomial_candidate(hypothesis)
    if adapter == PERMUTATION_MINIMUM_ADAPTER:
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            "The permutation formula has bounded exact evidence but no symbolic lower-bound proof adapter.",
        )
    return _unsupported(
        hypothesis,
        "candidate_symbolic_check",
        "No deterministic symbolic candidate adapter matches this synthesis task.",
    )


def _required_obligations(hypothesis: Hypothesis) -> list[str]:
    if hypothesis.proof_obligations:
        return list(hypothesis.proof_obligations)
    contract = hypothesis.metadata.get("research_contract")
    if isinstance(contract, dict):
        values = contract.get("required_obligations")
        if isinstance(values, list):
            return [str(value) for value in values]
    return []


def _typed_candidate(hypothesis: Hypothesis) -> TypedCandidate | None:
    return typed_candidate_from_metadata(
        hypothesis.metadata,
        candidate_answer=hypothesis.candidate_answer,
        candidate_kind=hypothesis.candidate_kind,
        fallback_claim=hypothesis.claim,
    )


def _candidate_values(hypothesis: Hypothesis) -> list[int]:
    typed = _typed_candidate(hypothesis)
    if typed is None or typed.representation is not TypedCandidateRepresentation.INTEGER_SET:
        return []
    return list(typed.integer_values)


def _symbolic_univariate_polynomial_candidate(hypothesis: Hypothesis) -> ExperimentResult:
    """Verify candidate sufficiency directly against immutable source polynomial atoms.

    This checker intentionally does *not* prove completeness.  Its only purpose is to establish
    that the candidate members are genuine solutions so PBAE may independently attempt absence
    closure.
    """
    typed = _typed_candidate(hypothesis)
    if typed is None or typed.representation is not TypedCandidateRepresentation.INTEGER_SET:
        return _invalid_candidate(
            hypothesis,
            "No admitted typed integer-set candidate is available.",
        )
    source = str(hypothesis.metadata.get("original_problem", "")).strip()
    if not source:
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            "The immutable original problem text is unavailable.",
        )

    # Reconstruct the deterministic ProblemSpec from the immutable source and then use exactly the
    # same conservative IR builder as the absence backend.  No LLM-produced assumptions are read.
    from math_research_agent.core.schemas import SemanticConventions
    from math_research_agent.proof_search.closure_backends import (
        AlgebraicConstraintIRBuilder,
        problem_binding_digest,
    )
    from math_research_agent.research.candidate_identity import problem_identity
    from math_research_agent.research.problem_analyzer import ProblemAnalyzer

    conventions_payload = hypothesis.metadata.get("semantic_conventions")
    try:
        conventions = (
            SemanticConventions.model_validate(conventions_payload)
            if isinstance(conventions_payload, dict)
            else None
        )
    except Exception:
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            "Stored authoritative semantic conventions are malformed; refusing reconstruction.",
        )
    problem = ProblemAnalyzer().analyze(source, semantic_conventions=conventions)

    stored_problem_identity = hypothesis.metadata.get("problem_identity")
    if isinstance(stored_problem_identity, str) and stored_problem_identity != problem_identity(problem):
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            "Reconstructed problem identity differs from the candidate's admission context.",
        )

    stored_contract = hypothesis.metadata.get("research_contract")
    reconstructed_contract = (
        problem.research_contract.model_dump(mode="json")
        if problem.research_contract is not None
        else None
    )
    if isinstance(stored_contract, dict) and reconstructed_contract != stored_contract:
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            "Reconstructed research contract differs from the candidate's admission contract.",
        )

    structured = hypothesis.metadata.get("structured_candidate")
    expected_binding = (
        structured.get("problem_binding_digest")
        if isinstance(structured, dict)
        else None
    )
    if isinstance(expected_binding, str) and expected_binding != problem_binding_digest(problem):
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            "Candidate discovery binding does not match reconstructed authoritative problem semantics.",
        )

    ir, reason = AlgebraicConstraintIRBuilder().build(problem, typed)
    if ir is None or not ir.relations:
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            f"No conservative algebraic source IR is available: {reason}.",
        )
    if not ir.source_constraint_complete:
        return _unsupported(
            hypothesis,
            "candidate_symbolic_check",
            (
                "The algebraic IR contains only necessary source constraints, not a complete "
                f"translation suitable for candidate sufficiency: {ir.source_coverage_reason}."
            ),
        )
    symbol = sp.Symbol(ir.variable_name)
    verified_values: list[int] = []
    for value in sorted(set(typed.integer_values)):
        substitution = {symbol: sp.Integer(value)}
        for relation in ir.relations:
            residual = sp.simplify(relation.residual.subs(substitution))
            truth = {
                "eq": residual == 0,
                "ne": residual != 0,
                "lt": bool(residual < 0),
                "le": bool(residual <= 0),
                "gt": bool(residual > 0),
                "ge": bool(residual >= 0),
            }[relation.operator]
            if not truth:
                return _candidate_counterexample(
                    hypothesis,
                    witness={
                        ir.variable_name: value,
                        "failed_relation": relation.source_text,
                        "residual": sp.sstr(residual),
                    },
                    tested=len(verified_values) + 1,
                    falsified_obligations=["candidate_sufficiency"],
                    notes="An exact source-polynomial substitution refuted a listed candidate value.",
                    tool_name="candidate_symbolic_check",
                )
        verified_values.append(value)

    return ExperimentResult(
        id=f"E-{hypothesis.id}-candidate-symbolic",
        hypothesis_id=hypothesis.id,
        tool_name="candidate_symbolic_check",
        status=ExperimentStatus.SYMBOLIC_SUPPORT,
        verification_level=VerificationLevel.SYMBOLIC,
        score_delta=0.20,
        input_data={"candidate_answer": hypothesis.candidate_answer},
        output_data={
            "source_problem_digest": ir.source_digest,
            "problem_binding_digest": ir.problem_binding_digest,
            "source_constraint_complete": True,
            "verified_candidate_values": verified_values,
            "solution_witnesses_validated": True,
            "validated_solution_witnesses": [
                {
                    "kind": "integer_solution",
                    "verification_level": int(VerificationLevel.SYMBOLIC),
                    "payload": {"value": value},
                }
                for value in verified_values
            ],
            "verified_obligations": ["candidate_sufficiency"],
            "obligation_levels": {
                "candidate_sufficiency": int(VerificationLevel.SYMBOLIC)
            },
            "missing_obligations": [
                obligation
                for obligation in _required_obligations(hypothesis)
                if obligation != "candidate_sufficiency"
            ],
            "universal_proof": False,
            "candidate_discovery_is_evidence": False,
        },
        notes=(
            "Every listed value satisfies every conservatively parsed source polynomial atom. "
            "This verifies sufficiency only; completeness remains a separate PBAE obligation."
        ),
    )


def _falsify_floor_sum(hypothesis: Hypothesis) -> ExperimentResult:
    typed = _typed_candidate(hypothesis)
    if typed is None or typed.representation is not TypedCandidateRepresentation.INTEGER_SET:
        return _invalid_candidate(hypothesis, "No admitted typed integer-set candidate is available.")
    candidates = set(typed.integer_values)
    limit = 80
    observed: list[int] = []
    for n in range(1, limit + 1):
        total = sum(
            (a * b) // (n + 1)
            for a in range(1, n + 1)
            for b in range(1, n + 1)
        )
        actual = 4 * total == n**3 - n**2 + 2
        predicted = n in candidates
        if actual:
            observed.append(n)
        if actual != predicted:
            witness = {
                "N": n,
                "actual_satisfies": actual,
                "candidate_includes": predicted,
                "sum": total,
            }
            return ExperimentResult(
                id=f"E-{hypothesis.id}-candidate-falsification",
                hypothesis_id=hypothesis.id,
                tool_name="candidate_falsification",
                status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
                verification_level=VerificationLevel.SAMPLED_TESTS,
                score_delta=-1.0,
                input_data={"candidate_answer": hypothesis.candidate_answer, "range": [1, limit]},
                output_data={
                    "candidate_counterexample_validated": True,
                    "tested_parameter_range": [1, limit],
                    "observed_solutions": observed,
                    "falsified_obligations": _required_obligations(hypothesis),
                },
                counterexample=witness,
                notes="Exact bounded enumeration found a mismatch between the candidate and the equation.",
            )
    return ExperimentResult(
        id=f"E-{hypothesis.id}-candidate-falsification",
        hypothesis_id=hypothesis.id,
        tool_name="candidate_falsification",
        status=ExperimentStatus.PASSED,
        verification_level=VerificationLevel.SAMPLED_TESTS,
        score_delta=0.25,
        input_data={"candidate_answer": hypothesis.candidate_answer, "range": [1, limit]},
        output_data={
            "tested_parameter_range": [1, limit],
            "observed_solutions": observed,
            "verified_obligations": _required_obligations(hypothesis),
            "obligation_levels": {
                obligation: int(VerificationLevel.SAMPLED_TESTS)
                for obligation in _required_obligations(hypothesis)
            },
            "obligation_scope": "bounded_parameter_range",
            "universal_proof": False,
        },
        notes="The complete candidate set matches exact enumeration on the bounded range only.",
    )


def _symbolic_floor_sum_sufficiency(hypothesis: Hypothesis) -> ExperimentResult:
    typed = _typed_candidate(hypothesis)
    if typed is None or typed.representation is not TypedCandidateRepresentation.INTEGER_SET:
        return _invalid_candidate(hypothesis, "No admitted typed integer-set candidate is available.")
    candidates = list(typed.integer_values)
    evidence: list[dict[str, int]] = []
    for n in candidates:
        if n < 1:
            return _invalid_candidate(hypothesis, f"Candidate N={n} is not positive.")
        total = sum(
            (a * b) // (n + 1)
            for a in range(1, n + 1)
            for b in range(1, n + 1)
        )
        lhs = 4 * total
        rhs = n**3 - n**2 + 2
        if lhs != rhs:
            return _invalid_candidate(
                hypothesis,
                f"Listed candidate N={n} does not satisfy the exact equation.",
            )
        evidence.append({"N": n, "four_times_sum": lhs, "polynomial_side": rhs})
    return ExperimentResult(
        id=f"E-{hypothesis.id}-candidate-symbolic",
        hypothesis_id=hypothesis.id,
        tool_name="candidate_symbolic_check",
        status=ExperimentStatus.SYMBOLIC_SUPPORT,
        verification_level=VerificationLevel.SYMBOLIC,
        score_delta=0.20,
        input_data={"candidate_answer": hypothesis.candidate_answer},
        output_data={
            "exact_candidate_evidence": evidence,
            "solution_witnesses_validated": True,
            "validated_solution_witnesses": [
                {
                    "kind": "integer_solution",
                    "verification_level": int(VerificationLevel.SYMBOLIC),
                    "payload": {"value": item["N"]},
                }
                for item in evidence
            ],
            "verified_obligations": ["candidate_sufficiency"],
            "obligation_levels": {"candidate_sufficiency": int(VerificationLevel.SYMBOLIC)},
            "missing_obligations": [
                obligation
                for obligation in _required_obligations(hypothesis)
                if obligation != "candidate_sufficiency"
            ],
            "universal_proof": False,
        },
        notes=(
            "Candidate sufficiency is vacuous for an explicitly empty set; completeness remains "
            "unproved."
            if not candidates
            else "Exact arithmetic verifies listed candidates, but does not prove completeness."
        ),
    )


def _falsify_permutation_minimum(hypothesis: Hypothesis) -> ExperimentResult:
    limit = 12
    rows: list[dict[str, int]] = []
    for a in range(1, limit + 1):
        actual = _assignment_minimum(a)
        predicted = _evaluate_minimum_formula(hypothesis, a)
        rows.append({"a": a, "actual": actual, "predicted": predicted})
        if predicted != actual:
            witness = {"a": a, "exact_minimum": actual, "candidate_value": predicted}
            return ExperimentResult(
                id=f"E-{hypothesis.id}-candidate-falsification",
                hypothesis_id=hypothesis.id,
                tool_name="candidate_falsification",
                status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
                verification_level=VerificationLevel.BOUNDED_EXHAUSTIVE,
                score_delta=-1.0,
                input_data={"candidate_answer": hypothesis.candidate_answer, "range": [1, limit]},
                output_data={
                    "candidate_counterexample_validated": True,
                    "exact_assignment_results": rows,
                    "falsified_obligations": _required_obligations(hypothesis),
                },
                counterexample=witness,
                notes="Exact finite assignment optimization contradicts the proposed formula.",
            )
    return ExperimentResult(
        id=f"E-{hypothesis.id}-candidate-falsification",
        hypothesis_id=hypothesis.id,
        tool_name="candidate_falsification",
        status=ExperimentStatus.PASSED,
        verification_level=VerificationLevel.SAMPLED_TESTS,
        score_delta=0.25,
        input_data={"candidate_answer": hypothesis.candidate_answer, "range": [1, limit]},
        output_data={
            "exact_assignment_results": rows,
            "solution_witnesses_validated": True,
            "validated_solution_witnesses": [
                {
                    "kind": "formula_value",
                    "verification_level": int(VerificationLevel.BOUNDED_EXHAUSTIVE),
                    "payload": {
                        "assignment": {"a": item["a"]},
                        "value": item["actual"],
                    },
                }
                for item in rows
            ],
            "verified_obligations": _required_obligations(hypothesis),
            "obligation_levels": {
                obligation: int(VerificationLevel.SAMPLED_TESTS)
                for obligation in _required_obligations(hypothesis)
            },
            "obligation_scope": "bounded_parameter_range_with_exhaustive_inner_domain",
            "universal_proof": False,
        },
        notes=(
            "For each tested a the permutation domain was exhausted exactly; the formula remains "
            "a sampled conjecture over the unbounded parameter a."
        ),
    )


def _evaluate_minimum_formula(hypothesis: Hypothesis, a: int) -> int:
    typed = _typed_candidate(hypothesis)
    if (
        typed is None
        or typed.representation is not TypedCandidateRepresentation.FORMULA
        or not typed.formula_expression
    ):
        raise ValueError("The optimization candidate has no admitted typed formula.")
    formula = typed.formula_expression
    free_symbols = sorted(
        sp.sympify(formula).free_symbols,
        key=lambda symbol: symbol.name,
    )
    if len(free_symbols) > 1:
        raise ValueError(
            f"The optimization formula has unsupported free variables: {free_symbols!r}."
        )
    substitutions = {free_symbols[0]: sp.Integer(a)} if free_symbols else {}
    try:
        value = sp.sympify(
            formula,
            locals={"floor": sp.floor, "ceil": sp.ceiling, "log": sp.log, "sqrt": sp.sqrt},
        ).subs(substitutions)
        if value.is_integer is not True:
            raise ValueError(f"Formula produced a non-integer value {value!r} for a={a}.")
        return int(value)
    except Exception as exc:
        raise ValueError(f"Could not evaluate admitted minimum formula: {formula!r}") from exc


def _falsify_functional_families(hypothesis: Hypothesis) -> ExperimentResult:
    typed = _typed_candidate(hypothesis)
    if typed is None or typed.representation is not TypedCandidateRepresentation.FUNCTION_FAMILY_SET:
        return _invalid_candidate(hypothesis, "No admitted typed function-family candidate is available.")
    families = list(typed.families)
    tested = 0
    side_status, side_diagnostics = _functional_side_condition_status(hypothesis, families)
    if side_status == "violated":
        return _candidate_counterexample(
            hypothesis,
            witness=side_diagnostics,
            tested=tested,
            falsified_obligations=["side_conditions"],
            notes="A proposed family violates the explicitly typed side-condition convention.",
        )

    for family in families:
        assignments = parameter_assignments(family)
        if not assignments:
            return _invalid_candidate(
                hypothesis,
                f"No sampled parameter assignment satisfies constraints for {family.expression!r}.",
            )
        for assignment in assignments:
            for x in (-2, -1, 0, 1, 2):
                for y in (-2, 0, 1):
                    for z in (-1, 0, 2):
                        tested += 1
                        residual = _functional_residual_numeric(
                            family, x=x, y=y, z=z, parameters=assignment
                        )
                        if residual != 0:
                            return _candidate_counterexample(
                                hypothesis,
                                witness={
                                    "family": family.expression,
                                    "parameters": _json_safe_exact_assignment(assignment),
                                    "x": x,
                                    "y": y,
                                    "z": z,
                                    "residual": _json_safe_exact_number(residual),
                                },
                                tested=tested,
                                falsified_obligations=["candidate_satisfaction"],
                                notes="A deterministic substitution refuted a proposed function family.",
                            )

    verified = ["candidate_satisfaction"]
    obligation_levels = {
        "candidate_satisfaction": int(VerificationLevel.SAMPLED_TESTS),
    }
    missing = ["candidate_completeness"]
    if side_status == "verified":
        verified.append("side_conditions")
        obligation_levels["side_conditions"] = int(VerificationLevel.SAMPLED_TESTS)
    else:
        missing.append("side_conditions")
    return ExperimentResult(
        id=f"E-{hypothesis.id}-candidate-falsification",
        hypothesis_id=hypothesis.id,
        tool_name="candidate_falsification",
        status=ExperimentStatus.PASSED,
        verification_level=VerificationLevel.SAMPLED_TESTS,
        score_delta=0.15,
        input_data={"candidate_answer": hypothesis.candidate_answer},
        output_data={
            "tested_substitutions": tested,
            "verified_obligations": verified,
            "obligation_levels": obligation_levels,
            "missing_obligations": sorted(missing),
            "side_condition_assessment": side_diagnostics,
            "obligation_scope": "deterministic_sample_grid",
            "universal_proof": False,
        },
        notes=(
            (
                "Candidate satisfaction and side conditions are vacuous for an explicitly empty "
                "family set. "
                if not families
                else "The candidate families survived deterministic substitutions. "
            )
            + (
                "The side condition is valid under every recorded convention. "
                if side_status == "verified"
                else "The source's linear-function convention is ambiguous, so the side condition is unverified. "
            )
            + "Completeness is untouched."
        ),
    )

def _symbolic_functional_families(hypothesis: Hypothesis) -> ExperimentResult:
    typed = _typed_candidate(hypothesis)
    if typed is None or typed.representation is not TypedCandidateRepresentation.FUNCTION_FAMILY_SET:
        return _invalid_candidate(hypothesis, "No admitted typed function-family candidate is available.")
    families = list(typed.families)
    side_status, side_diagnostics = _functional_side_condition_status(hypothesis, families)
    if side_status == "violated":
        return _candidate_counterexample(
            hypothesis,
            witness=side_diagnostics,
            tested=0,
            falsified_obligations=["side_conditions"],
            notes="Symbolic analysis refuted the explicitly typed side condition.",
            tool_name="candidate_symbolic_check",
        )

    x, y, z = sp.symbols("x y z", real=True)
    left_arg = x**2 * y + y**2 * z + z**2 * x
    right_arg = x * y**2 + y * z**2 + z * x**2
    evidence: list[dict[str, Any]] = []
    validated_solution_witnesses: list[dict[str, Any]] = []
    for family in families:
        variable = sp.Symbol(family.variable, real=True)
        parameter_symbols = {name: sp.Symbol(name, real=True) for name in family.parameters}
        parsed = sp.sympify(
            family.expression,
            locals={family.variable: variable, **parameter_symbols},
        )
        g = lambda value: parsed.subs(variable, value)
        residual = sp.factor(
            4 * g(left_arg)
            - (g(y) - g(x)) * (g(z) - g(y)) * (g(x) - g(z))
            - 4 * g(right_arg)
        )
        if residual != 0:
            witness, tested = _exact_functional_counterexample(family, residual=residual)
            if witness is not None:
                return _candidate_counterexample(
                    hypothesis,
                    witness=witness,
                    tested=tested,
                    falsified_obligations=["candidate_satisfaction"],
                    notes=(
                        "A nonzero symbolic residual plus an exact constraint-satisfying "
                        "substitution refuted a proposed function family."
                    ),
                    tool_name="candidate_symbolic_check",
                )
            return _unsupported(
                hypothesis,
                "candidate_symbolic_check",
                (
                    "The symbolic residual is constraint-sensitive and no exact admitted "
                    "parameter/substitution witness was found; symbolic support and refutation "
                    "are both withheld."
                ),
            )
        evidence.append(
            {
                "family": family.expression,
                "constraints": list(family.canonical_constraints),
                "residual": "0",
            }
        )
        assignments = parameter_assignments(family, max_assignments=1)
        if assignments:
            assignment = assignments[0]
            concrete = sp.expand(
                parsed.subs(
                    {
                        parameter_symbols[name]: value
                        for name, value in assignment.items()
                    }
                )
            )
            validated_solution_witnesses.append(
                {
                    "kind": "function_solution",
                    "verification_level": int(VerificationLevel.SYMBOLIC),
                    "payload": {
                        "function_name": family.function_name,
                        "variable": family.variable,
                        "expression": sp.sstr(concrete),
                        "parameters": {
                            key: sp.sstr(value)
                            for key, value in sorted(assignment.items())
                        },
                        "source_family": family.expression,
                    },
                }
            )

    verified = ["candidate_satisfaction"]
    obligation_levels = {
        "candidate_satisfaction": int(VerificationLevel.SYMBOLIC),
    }
    missing = ["candidate_completeness"]
    if side_status == "verified":
        verified.append("side_conditions")
        obligation_levels["side_conditions"] = int(VerificationLevel.SYMBOLIC)
    else:
        missing.append("side_conditions")
    return ExperimentResult(
        id=f"E-{hypothesis.id}-candidate-symbolic",
        hypothesis_id=hypothesis.id,
        tool_name="candidate_symbolic_check",
        status=ExperimentStatus.SYMBOLIC_SUPPORT,
        verification_level=VerificationLevel.SYMBOLIC,
        score_delta=0.25,
        input_data={"candidate_answer": hypothesis.candidate_answer},
        output_data={
            "symbolic_family_evidence": evidence,
            "solution_witnesses_validated": side_status == "verified",
            "validated_solution_witnesses": (
                validated_solution_witnesses if side_status == "verified" else []
            ),
            "verified_obligations": verified,
            "obligation_levels": obligation_levels,
            "missing_obligations": sorted(missing),
            "side_condition_assessment": side_diagnostics,
            "universal_proof": False,
        },
        notes=(
            (
                "Candidate satisfaction and side conditions are vacuous for an explicitly empty "
                "family set. "
                if not families
                else "SymPy proves that every listed family satisfies the identity. "
            )
            + (
                "The side condition is valid under every recorded convention. "
                if side_status == "verified"
                else "The side condition remains convention-dependent. "
            )
            + "No completeness proof excludes other functions."
        ),
    )

def _exact_functional_counterexample(
    family: TypedFunctionFamily,
    *,
    residual: sp.Expr,
) -> tuple[dict[str, Any] | None, int]:
    tested = 0
    for assignment in parameter_assignments(family):
        for x in (-2, -1, 0, 1, 2):
            for y in (-2, 0, 1):
                for z in (-1, 0, 2):
                    tested += 1
                    exact = _functional_residual_numeric(
                        family,
                        x=x,
                        y=y,
                        z=z,
                        parameters=assignment,
                    )
                    if exact != 0:
                        return (
                            {
                                "family": family.expression,
                                "parameters": _json_safe_exact_assignment(assignment),
                                "x": x,
                                "y": y,
                                "z": z,
                                "residual": _json_safe_exact_number(exact),
                                "symbolic_residual": sp.sstr(residual),
                            },
                            tested,
                        )
    return None, tested


def _functional_side_condition_status(
    hypothesis: Hypothesis,
    families: list[TypedFunctionFamily],
) -> tuple[str, dict[str, Any]]:
    contract = hypothesis.metadata.get("research_contract")
    raw_conditions = contract.get("side_conditions", []) if isinstance(contract, dict) else []
    linear_conditions = [
        condition
        for condition in raw_conditions
        if isinstance(condition, dict) and condition.get("kind") == "exclude_linear_functions"
    ]
    if not linear_conditions:
        return "verified", {"status": "not_applicable", "conventions_checked": []}

    condition = linear_conditions[0]
    semantics = str(condition.get("semantics", SideConditionSemantics.EXPLICIT.value))
    if semantics == SideConditionSemantics.AMBIGUOUS.value:
        alternatives = [str(value) for value in condition.get("alternatives", [])]
        statuses = {
            _family_diagnostic_label(family): _family_can_instantiate_affine(family)
            for family in families
        }
        # The affine convention is the stricter of the two recorded meanings. If no allowed
        # parameter assignment can make any family affine, every family is non-linear under both.
        if all(status is False for status in statuses.values()):
            return "verified", {
                "status": "verified_under_all_recorded_conventions",
                "conventions_checked": alternatives,
                "parameter_degeneracy_checked": True,
            }
        return "ambiguous", {
            "status": "ambiguous_source_semantics",
            "source_text": condition.get("source_text"),
            "alternatives": alternatives,
            "family_affine_member_status": {
                family: "yes" if status is True else "unknown" if status is None else "no"
                for family, status in statuses.items()
            },
            "diagnostics": list(condition.get("diagnostics", [])),
        }

    interpretation = str(condition.get("interpretation") or "")
    if interpretation == "exclude_affine_degree_at_most_one":
        statuses = {
            _family_diagnostic_label(family): _family_can_instantiate_affine(family)
            for family in families
        }
        violating = next((family for family, status in statuses.items() if status is True), None)
        if violating is not None:
            return "violated", {
                "status": "violated",
                "interpretation": interpretation,
                "family": violating,
                "parameter_degeneracy_checked": True,
            }
        if any(status is None for status in statuses.values()):
            return "ambiguous", {
                "status": "side_condition_not_decidable_by_adapter",
                "interpretation": interpretation,
                "family_affine_member_status": statuses,
            }
        return "verified", {
            "status": "verified",
            "interpretation": interpretation,
            "parameter_degeneracy_checked": True,
        }

    if interpretation == "exclude_through_origin_linear":
        statuses = {
            _family_diagnostic_label(family): _family_can_instantiate_through_origin_linear(family)
            for family in families
        }
        violating = next((family for family, status in statuses.items() if status is True), None)
        if violating is not None:
            return "violated", {
                "status": "violated",
                "interpretation": interpretation,
                "family": violating,
                "parameter_degeneracy_checked": True,
            }
        if any(status is None for status in statuses.values()):
            return "ambiguous", {
                "status": "side_condition_not_decidable_by_adapter",
                "interpretation": interpretation,
                "family_linear_member_status": statuses,
            }
        return "verified", {
            "status": "verified",
            "interpretation": interpretation,
            "parameter_degeneracy_checked": True,
        }

    return "ambiguous", {
        "status": "unsupported_side_condition_interpretation",
        "interpretation": interpretation,
    }


def _family_diagnostic_label(family: TypedFunctionFamily) -> str:
    constraints = ",".join(sorted(family.canonical_constraints)) or "unconstrained"
    return f"{family.expression} [{constraints}]"


def _family_can_instantiate_affine(family: TypedFunctionFamily) -> bool | None:
    return _family_can_satisfy_polynomial_shape(family, require_zero_intercept=False)


def _family_can_instantiate_through_origin_linear(
    family: TypedFunctionFamily,
) -> bool | None:
    return _family_can_satisfy_polynomial_shape(family, require_zero_intercept=True)


def _family_can_satisfy_polynomial_shape(
    family: TypedFunctionFamily,
    *,
    require_zero_intercept: bool,
) -> bool | None:
    variable = sp.Symbol(family.variable, real=True)
    parameters = {name: sp.Symbol(name, real=True) for name in family.parameters}
    try:
        expression = sp.sympify(
            family.expression,
            locals={family.variable: variable, **parameters},
        )
        polynomial = sp.Poly(expression, variable)
    except Exception:
        # A non-polynomial family can degenerate when a parameter nulls the non-linear term.
        # Without a complete symbolic eliminator, withholding verification is safer than a false
        # side-condition certificate.
        return None

    equations: list[sp.Expr] = []
    for (degree,), coefficient in polynomial.terms():
        if degree >= 2:
            equations.append(sp.simplify(coefficient))
    if require_zero_intercept:
        equations.append(sp.simplify(polynomial.nth(0)))

    unresolved: list[sp.Expr] = []
    parameter_symbols = list(parameters.values())
    parameter_set = set(parameter_symbols)
    for equation in equations:
        if equation == 0:
            continue
        if not (equation.free_symbols & parameter_set):
            return False
        unresolved.append(equation)
    if not unresolved:
        return True
    if not parameter_symbols:
        return False

    try:
        solutions = sp.solve(unresolved, parameter_symbols, dict=True)
    except Exception:
        return None
    if isinstance(solutions, dict):
        solutions = [solutions]
    if not isinstance(solutions, list):
        return None
    if not solutions:
        return False
    return any(_solution_is_constraint_compatible(family, solution) for solution in solutions)


def _solution_is_constraint_compatible(
    family: TypedFunctionFamily,
    solution: dict[sp.Symbol, Any],
) -> bool:
    """Check all admitted parameter constraints jointly after a degeneracy solution.

    Returning after the first unresolved inequality is unsound.  For example, the shape equation
    may imply ``p0=-p1`` while the family requires both ``p0>0`` and ``p1>0``.  Each relation is
    individually symbolic after substitution, but their conjunction is impossible.
    """

    if any(sp.sympify(value).is_real is False for value in solution.values()):
        return False
    symbols = {name: sp.Symbol(name, real=True) for name in family.parameters}
    relations: list[sp.Expr] = []
    try:
        for raw in family.canonical_constraints:
            simplified = sp.simplify(sp.sympify(raw, locals=symbols).subs(solution))
            if simplified in {sp.false, False}:
                return False
            if simplified not in {sp.true, True}:
                relations.append(simplified)
    except Exception:
        # Unknown compatibility means the degenerate member cannot safely be excluded.
        return True
    if not relations:
        return True
    try:
        satisfiable = sp.satisfiable(sp.And(*relations), use_lra_theory=True)
    except Exception:
        return True
    return satisfiable is not False

def _functional_families(hypothesis: Hypothesis) -> list[TypedFunctionFamily]:
    typed = _typed_candidate(hypothesis)
    if (
        typed is None
        or typed.representation is not TypedCandidateRepresentation.FUNCTION_FAMILY_SET
    ):
        return []
    return list(typed.families)


def _functional_residual_numeric(
    family: TypedFunctionFamily,
    *,
    x: int,
    y: int,
    z: int,
    parameters: Mapping[str, int | sp.Rational],
) -> sp.Expr:
    """Evaluate the residual exactly; never truncate a non-integral counterexample."""

    variable = sp.Symbol(family.variable, real=True)
    locals_map: dict[str, Any] = {family.variable: variable}
    locals_map.update({name: sp.Rational(value) for name, value in parameters.items()})
    parsed = sp.sympify(family.expression, locals=locals_map)
    g = lambda value: parsed.subs(variable, sp.Integer(value))
    left_arg = x**2 * y + y**2 * z + z**2 * x
    right_arg = x * y**2 + y * z**2 + z * x**2
    return sp.factor(
        4 * g(left_arg)
        - (g(y) - g(x)) * (g(z) - g(y)) * (g(x) - g(z))
        - 4 * g(right_arg)
    )


def _json_safe_exact_assignment(
    assignment: Mapping[str, int | sp.Rational],
) -> dict[str, int | str]:
    return {name: _json_safe_exact_number(value) for name, value in assignment.items()}


def _json_safe_exact_number(value: int | sp.Expr) -> int | str:
    exact = sp.sympify(value)
    if exact.is_Integer:
        return int(exact)
    return sp.sstr(exact)


def _candidate_counterexample(
    hypothesis: Hypothesis,
    *,
    witness: dict[str, Any],
    tested: int,
    falsified_obligations: list[str],
    notes: str,
    tool_name: str = "candidate_falsification",
) -> ExperimentResult:
    return ExperimentResult(
        id=f"E-{hypothesis.id}-{tool_name}-counterexample",
        hypothesis_id=hypothesis.id,
        tool_name=tool_name,
        status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
        verification_level=(
            VerificationLevel.SYMBOLIC
            if tool_name == "candidate_symbolic_check"
            else VerificationLevel.SAMPLED_TESTS
        ),
        score_delta=-1.0,
        input_data={"candidate_answer": hypothesis.candidate_answer},
        output_data={
            "candidate_counterexample_validated": True,
            "tested_substitutions": tested,
            "falsified_obligations": falsified_obligations,
        },
        counterexample=witness,
        notes=notes,
    )


@lru_cache(maxsize=64)
def _assignment_minimum(a: int) -> int:
    costs = [[(value + 1) // (index + 1) for value in range(a)] for index in range(a)]

    @lru_cache(maxsize=None)
    def dp(index: int, used_mask: int) -> int:
        if index == a:
            return 0
        return min(
            costs[index][value]
            + dp(index + 1, used_mask | (1 << value))
            for value in range(a)
            if not used_mask & (1 << value)
        )

    return dp(0, 0)


def _invalid_candidate(hypothesis: Hypothesis, reason: str) -> ExperimentResult:
    return ExperimentResult(
        id=f"E-{hypothesis.id}-candidate-invalid",
        hypothesis_id=hypothesis.id,
        tool_name="candidate_validation",
        status=ExperimentStatus.FAILED,
        verification_level=VerificationLevel.UNCHECKED,
        score_delta=-0.5,
        input_data={"candidate_answer": hypothesis.candidate_answer},
        output_data={"candidate_invalid": True, "reason": reason},
        notes=reason,
    )


def _unsupported(
    hypothesis: Hypothesis,
    tool_name: str,
    reason: str,
) -> ExperimentResult:
    return ExperimentResult(
        id=f"E-{hypothesis.id}-{tool_name}",
        hypothesis_id=hypothesis.id,
        tool_name=tool_name,
        status=ExperimentStatus.UNSUPPORTED,
        verification_level=VerificationLevel.UNCHECKED,
        input_data={"candidate_answer": hypothesis.candidate_answer},
        notes=reason,
    )
