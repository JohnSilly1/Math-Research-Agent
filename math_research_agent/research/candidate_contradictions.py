from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

import sympy as sp

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    Hypothesis,
    HypothesisStatus,
    ProblemSpec,
    TypedCandidate,
    TypedCandidateRepresentation,
    TypedFunctionFamily,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.research.candidate_identity import candidate_identity_for_hypothesis
from math_research_agent.research.obligation_evidence import trusted_experiment_obligation_levels
from math_research_agent.research.typed_candidate import (
    parameter_assignments,
    parameter_assignment_satisfies,
    safe_parse_typed_expression,
    typed_candidate_from_metadata,
)


_POSITIVE_STATUSES = {
    ExperimentStatus.PASSED,
    ExperimentStatus.SYMBOLIC_SUPPORT,
    ExperimentStatus.FORMAL_ACCEPTED,
}

_COMPLETENESS_LIKE_OBLIGATIONS = {
    "candidate_completeness",
    "candidate_necessity",
    "global_lower_bound",
    "global_upper_bound",
}


@dataclass(frozen=True, slots=True)
class CandidateExistenceWitness:
    """A tool-validated concrete solution carried across competing answer candidates.

    The object is intentionally existential.  It can refute an answer that claims to list every
    solution, but it cannot prove the source candidate complete.  Only symbolic/formal pointwise
    certificates are admitted; sampled survival is never promoted to a cross-candidate witness.
    """

    source_hypothesis_id: str
    source_experiment_ids: tuple[str, ...]
    kind: str
    payload: dict[str, Any]
    verification_level: VerificationLevel
    certificate: dict[str, Any]

    @property
    def digest(self) -> str:
        raw = json.dumps(
            {
                "source_hypothesis_id": self.source_hypothesis_id,
                "source_experiment_ids": self.source_experiment_ids,
                "kind": self.kind,
                "payload": self.payload,
                "verification_level": int(self.verification_level),
                "certificate": self.certificate,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _formula_value_is_backed_by_exact_assignment_rows(
    payload: dict[str, Any], raw_rows: Any
) -> bool:
    """Validate the narrow local-scope exception for exact optimization point witnesses."""

    assignment = payload.get("assignment")
    value = payload.get("value")
    if not isinstance(assignment, dict) or not assignment or not isinstance(raw_rows, list):
        return False
    # Current deterministic optimization adapters use one scalar assignment and record the exact
    # optimum as ``actual``.  Keep the generic witness protocol conservative until a richer typed
    # exact-point certificate exists.
    if len(assignment) != 1:
        return False
    variable, assigned_value = next(iter(assignment.items()))
    if isinstance(assigned_value, bool) or not isinstance(assigned_value, int):
        return False
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        if row.get(variable) == assigned_value and row.get("actual") == value:
            return True
    return False


@dataclass(frozen=True, slots=True)
class CandidateContainmentDecision:
    outside: bool | None
    reason: str
    certificate: dict[str, Any]


class CandidateContradictionPropagator:
    """Propagate exact existential evidence across competing synthesis candidates.

    One candidate may provide a concrete, exact solution that lies outside another candidate's
    admitted answer set.  That is a decisive counterexample to the latter candidate's completeness
    claim.  The propagator is deliberately conservative:

    * it never uses LLM-only or sampled survival as an existential certificate;
    * it never equates syntactic inequality with mathematical non-membership;
    * unsupported containment checks return ``unknown`` rather than refuting anything;
    * derived counterexamples cost zero compute and remain fully auditable.
    """

    def propagate(
        self,
        state: TaskState,
        hypotheses: Iterable[Hypothesis] | None = None,
    ) -> list[ExperimentResult]:
        problem = state.problem_spec
        if problem is None or problem.research_contract is None:
            return []
        if not problem.research_contract.requires_concrete_answer:
            return []

        candidates = list(hypotheses if hypotheses is not None else state.hypotheses)
        witnesses = self._collect_witnesses(candidates)
        if not witnesses:
            return []

        # Compute every contradiction from one immutable evidence snapshot before mutating any
        # status.  Otherwise iteration order can make two incomplete disjoint candidates behave
        # asymmetrically: the first refutation would incorrectly suppress the still-valid concrete
        # witness carried by its source candidate.
        planned: list[
            tuple[Hypothesis, CandidateExistenceWitness, CandidateContainmentDecision]
        ] = []
        ordered_witnesses = sorted(
            witnesses,
            key=lambda item: (item.source_hypothesis_id, item.digest),
        )
        for target in candidates:
            if target.status in {HypothesisStatus.REFUTED, HypothesisStatus.DEPRECATED}:
                continue
            if target.metadata.get("candidate_executable") is not True:
                continue
            target_typed = _typed(target)
            if target_typed is None:
                continue
            target_identity, _ = candidate_identity_for_hypothesis(target)

            for witness in ordered_witnesses:
                if witness.source_hypothesis_id == target.id:
                    continue
                source = state.get_hypothesis(witness.source_hypothesis_id)
                if source is None:
                    continue
                source_identity, _ = candidate_identity_for_hypothesis(source)
                if source_identity == target_identity:
                    continue
                decision = self._contains_witness(problem, target_typed, witness)
                if decision.outside is True:
                    planned.append((target, witness, decision))
                    break

        results: list[ExperimentResult] = []
        for target, witness, decision in planned:
            result = self._refutation_result(target, witness, decision)
            state.add_experiment_result(result)
            target.status = HypothesisStatus.REFUTED
            target.metadata["refuted_by_cross_candidate_witness"] = True
            target.metadata["refuted_by_hypothesis_id"] = witness.source_hypothesis_id
            target.metadata["cross_candidate_witness_digest"] = witness.digest
            state.add_event(
                "cross_candidate_contradiction_propagated",
                {
                    "target_hypothesis_id": target.id,
                    "source_hypothesis_id": witness.source_hypothesis_id,
                    "source_experiment_ids": list(witness.source_experiment_ids),
                    "witness_kind": witness.kind,
                    "witness_digest": witness.digest,
                    "verification_level": int(witness.verification_level),
                    "containment_reason": decision.reason,
                    "derived_evidence": True,
                    "compute_units": 0,
                },
            )
            results.append(result)
        return results

    def _collect_witnesses(
        self,
        hypotheses: Iterable[Hypothesis],
    ) -> list[CandidateExistenceWitness]:
        collected: list[CandidateExistenceWitness] = []
        seen: set[str] = set()
        for hypothesis in hypotheses:
            # A candidate can be incomplete/refuted while still carrying a valid concrete
            # solution.  Exact existential evidence survives that status change and remains a
            # legitimate counterexample to another candidate's completeness claim.
            typed = _typed(hypothesis)
            if typed is None:
                continue
            for witness in self._witnesses_for_hypothesis(hypothesis, typed):
                if witness.digest in seen:
                    continue
                seen.add(witness.digest)
                collected.append(witness)
        return collected

    def _witnesses_for_hypothesis(
        self,
        hypothesis: Hypothesis,
        typed: TypedCandidate,
    ) -> list[CandidateExistenceWitness]:
        witnesses: list[CandidateExistenceWitness] = []
        for experiment in hypothesis.experiments:
            if experiment.status not in _POSITIVE_STATUSES:
                continue
            if experiment.output_data.get("claim_support") is False:
                continue
            if experiment.output_data.get("candidate_counterexample_validated") is True:
                continue

            explicit = experiment.output_data.get("validated_solution_witnesses")
            explicit_validated = (
                experiment.output_data.get("solution_witnesses_validated") is True
            )
            if explicit_validated and isinstance(explicit, list):
                witnesses.extend(
                    self._validated_explicit_witnesses(
                        hypothesis,
                        typed,
                        experiment,
                        explicit,
                    )
                )
                continue

            if experiment.verification_level < VerificationLevel.SYMBOLIC:
                continue

            # Backward-compatible extraction from existing symbolic adapters.  This is still
            # certificate-driven: exact pointwise evidence or a zero symbolic residual plus a
            # verified side-condition is required.
            if typed.representation is TypedCandidateRepresentation.INTEGER_SET:
                witnesses.extend(
                    self._integer_witnesses_from_exact_evidence(
                        hypothesis, typed, experiment
                    )
                )
            elif typed.representation is TypedCandidateRepresentation.FUNCTION_FAMILY_SET:
                witnesses.extend(
                    self._function_witnesses_from_symbolic_evidence(
                        hypothesis, typed, experiment
                    )
                )
        return witnesses

    @staticmethod
    def _validated_explicit_witnesses(
        hypothesis: Hypothesis,
        typed: TypedCandidate,
        experiment: ExperimentResult,
        raw_witnesses: list[Any],
    ) -> list[CandidateExistenceWitness]:
        witnesses: list[CandidateExistenceWitness] = []
        for raw in raw_witnesses:
            if not isinstance(raw, dict):
                continue
            kind = raw.get("kind")
            payload = raw.get("payload")
            if kind not in {
                "integer_solution",
                "function_solution",
                "formula_value",
            }:
                continue
            if not isinstance(payload, dict):
                continue
            try:
                declared_witness_level = VerificationLevel(
                    int(raw.get("verification_level", experiment.verification_level))
                )
            except (TypeError, ValueError):
                continue
            minimum_level = (
                VerificationLevel.SYMBOLIC
                if kind == "function_solution"
                else VerificationLevel.BOUNDED_EXHAUSTIVE
            )
            # Witness scope and aggregate claim scope are not identical.  A sampled optimization
            # experiment may contain an *exactly exhausted point assignment* (for example a=8)
            # even though the universal formula remains only sampled over a.  Preserve that local
            # bounded-exhaustive witness, but do not permit arbitrary nested level escalation.
            witness_level = declared_witness_level
            if witness_level > experiment.verification_level:
                exact_point_scope = (
                    kind == "formula_value"
                    and witness_level is VerificationLevel.BOUNDED_EXHAUSTIVE
                    and experiment.verification_level >= VerificationLevel.SAMPLED_TESTS
                    and experiment.output_data.get("obligation_scope")
                    == "bounded_parameter_range_with_exhaustive_inner_domain"
                    and _formula_value_is_backed_by_exact_assignment_rows(
                        payload, experiment.output_data.get("exact_assignment_results")
                    )
                )
                if not exact_point_scope:
                    continue
            # FORMAL authority always requires a FORMAL_ACCEPTED parent experiment; local
            # point-scope exceptions never cross the machine-checked proof boundary.
            if (
                witness_level is VerificationLevel.FORMAL
                and experiment.status is not ExperimentStatus.FORMAL_ACCEPTED
            ):
                continue
            if witness_level < minimum_level:
                continue
            if not _witness_belongs_to_source_candidate(typed, kind, payload):
                continue
            witnesses.append(
                CandidateExistenceWitness(
                    source_hypothesis_id=hypothesis.id,
                    source_experiment_ids=(experiment.id,),
                    kind=kind,
                    payload=dict(payload),
                    verification_level=witness_level,
                    certificate={
                        "method": "explicit_validated_solution_witness",
                        "source_tool": experiment.tool_name,
                        "source_output_digest": _digest(experiment.output_data),
                    },
                )
            )
        return witnesses

    @staticmethod
    def _integer_witnesses_from_exact_evidence(
        hypothesis: Hypothesis,
        typed: TypedCandidate,
        experiment: ExperimentResult,
    ) -> list[CandidateExistenceWitness]:
        levels = trusted_experiment_obligation_levels(
            experiment, declared_obligations=["candidate_sufficiency"]
        )
        sufficiency = levels.get("candidate_sufficiency", VerificationLevel.UNCHECKED)
        if sufficiency < VerificationLevel.SYMBOLIC:
            return []
        exact = experiment.output_data.get("exact_candidate_evidence")
        if not isinstance(exact, list):
            return []

        evidenced_values: set[int] = set()
        for item in exact:
            if not isinstance(item, dict):
                continue
            for key in ("N", "n", "value", "candidate"):
                value = item.get(key)
                if isinstance(value, int) and value in typed.integer_values:
                    evidenced_values.add(value)
                    break
        return [
            CandidateExistenceWitness(
                source_hypothesis_id=hypothesis.id,
                source_experiment_ids=(experiment.id,),
                kind="integer_solution",
                payload={"value": value},
                verification_level=min(experiment.verification_level, sufficiency),
                certificate={
                    "method": "exact_candidate_evidence",
                    "source_tool": experiment.tool_name,
                    "source_output_digest": _digest(experiment.output_data),
                },
            )
            for value in sorted(evidenced_values)
        ]

    @staticmethod
    def _function_witnesses_from_symbolic_evidence(
        hypothesis: Hypothesis,
        typed: TypedCandidate,
        experiment: ExperimentResult,
    ) -> list[CandidateExistenceWitness]:
        if not typed.families:
            return []
        levels = trusted_experiment_obligation_levels(
            experiment,
            declared_obligations=["candidate_satisfaction", "side_conditions"],
        )
        satisfaction = levels.get("candidate_satisfaction", VerificationLevel.UNCHECKED)
        side_conditions = levels.get("side_conditions", VerificationLevel.UNCHECKED)
        if min(satisfaction, side_conditions) < VerificationLevel.SYMBOLIC:
            return []
        evidence = experiment.output_data.get("symbolic_family_evidence")
        if not isinstance(evidence, list):
            return []
        zero_families = {
            str(item.get("family"))
            for item in evidence
            if isinstance(item, dict) and str(item.get("residual")) == "0"
        }
        witnesses: list[CandidateExistenceWitness] = []
        for family in typed.families:
            if family.expression not in zero_families:
                continue
            assignments = parameter_assignments(family, max_assignments=1)
            if not assignments:
                continue
            assignment = assignments[0]
            try:
                variable = sp.Symbol(family.variable, real=True)
                parameter_symbols = {
                    name: sp.Symbol(name, real=True) for name in family.parameters
                }
                expression = safe_parse_typed_expression(
                    family.expression,
                    preferred_variable=family.variable,
                )
                concrete = sp.expand(
                    expression.subs(
                        {
                            parameter_symbols[name]: value
                            for name, value in assignment.items()
                        }
                    )
                )
                if concrete.free_symbols - {variable}:
                    continue
            except Exception:
                continue
            witnesses.append(
                CandidateExistenceWitness(
                    source_hypothesis_id=hypothesis.id,
                    source_experiment_ids=(experiment.id,),
                    kind="function_solution",
                    payload={
                        "function_name": family.function_name,
                        "variable": family.variable,
                        "expression": sp.sstr(concrete),
                        "parameters": {
                            key: sp.sstr(value) for key, value in sorted(assignment.items())
                        },
                        "source_family": family.expression,
                    },
                    verification_level=min(
                        experiment.verification_level,
                        satisfaction,
                        side_conditions,
                    ),
                    certificate={
                        "method": "zero_symbolic_family_residual_with_verified_side_conditions",
                        "source_tool": experiment.tool_name,
                        "source_output_digest": _digest(experiment.output_data),
                    },
                )
            )
        return witnesses

    @staticmethod
    def _contains_witness(
        problem: ProblemSpec,
        target: TypedCandidate,
        witness: CandidateExistenceWitness,
    ) -> CandidateContainmentDecision:
        if target.task_kind is not problem.task_kind:
            return CandidateContainmentDecision(
                outside=None,
                reason="target_task_kind_mismatch",
                certificate={"supported": False},
            )

        if (
            target.representation is TypedCandidateRepresentation.INTEGER_SET
            and witness.kind == "integer_solution"
        ):
            value = witness.payload.get("value")
            if not isinstance(value, int):
                return CandidateContainmentDecision(
                    outside=None,
                    reason="malformed_integer_witness",
                    certificate={"supported": False},
                )
            included = value in target.integer_values
            return CandidateContainmentDecision(
                outside=not included,
                reason=(
                    "validated_integer_solution_is_outside_candidate_set"
                    if not included
                    else "validated_integer_solution_is_already_in_candidate_set"
                ),
                certificate={
                    "method": "exact_integer_set_membership",
                    "value": value,
                    "candidate_values": list(target.integer_values),
                    "included": included,
                },
            )

        if (
            target.representation is TypedCandidateRepresentation.FUNCTION_FAMILY_SET
            and witness.kind == "function_solution"
        ):
            if not target.families:
                return CandidateContainmentDecision(
                    outside=True,
                    reason="validated_function_solution_refutes_empty_family_set",
                    certificate={
                        "method": "empty_function_family_set_membership",
                        "candidate_family_count": 0,
                    },
                )
            raw_expression = witness.payload.get("expression")
            raw_variable = witness.payload.get("variable")
            if not isinstance(raw_expression, str) or not isinstance(raw_variable, str):
                return CandidateContainmentDecision(
                    outside=None,
                    reason="malformed_function_witness",
                    certificate={"supported": False},
                )
            decisions = [
                _function_family_membership(
                    family,
                    witness_expression=raw_expression,
                    witness_variable=raw_variable,
                )
                for family in target.families
            ]
            matching = next((item for item in decisions if item[0] is True), None)
            unresolved = any(item[0] is None for item in decisions)
            if matching is not None:
                return CandidateContainmentDecision(
                    outside=False,
                    reason="validated_function_solution_matches_candidate_family",
                    certificate={
                        "method": "exact_function_family_membership",
                        "matching_family": matching[1],
                        "membership_certificate": matching[2],
                    },
                )
            if unresolved:
                return CandidateContainmentDecision(
                    outside=None,
                    reason="parameterized_family_containment_not_proved",
                    certificate={
                        "supported": False,
                        "family_decisions": [item[2] for item in decisions],
                    },
                )
            return CandidateContainmentDecision(
                outside=True,
                reason="validated_function_solution_is_outside_candidate_families",
                certificate={
                    "method": "exact_function_family_nonmembership",
                    "family_decisions": [item[2] for item in decisions],
                },
            )

        if (
            target.representation is TypedCandidateRepresentation.FORMULA
            and witness.kind == "formula_value"
        ):
            return _formula_value_containment(target, witness)

        return CandidateContainmentDecision(
            outside=None,
            reason="candidate_representation_containment_not_supported",
            certificate={
                "supported": False,
                "target_representation": target.representation.value,
                "witness_kind": witness.kind,
            },
        )

    @staticmethod
    def _refutation_result(
        target: Hypothesis,
        witness: CandidateExistenceWitness,
        decision: CandidateContainmentDecision,
    ) -> ExperimentResult:
        falsified = sorted(
            set(target.proof_obligations) & _COMPLETENESS_LIKE_OBLIGATIONS
        ) or ["candidate_completeness"]
        digest = hashlib.sha256(
            f"{target.id}:{witness.digest}:{decision.reason}".encode("utf-8")
        ).hexdigest()[:16]
        counterexample = {
            "kind": "validated_solution_outside_candidate",
            "source_hypothesis_id": witness.source_hypothesis_id,
            "source_experiment_ids": list(witness.source_experiment_ids),
            "witness_kind": witness.kind,
            "witness": witness.payload,
            "witness_digest": witness.digest,
        }
        return ExperimentResult(
            id=f"E-{target.id}-cross-candidate-{digest}",
            hypothesis_id=target.id,
            tool_name="cross_candidate_contradiction",
            status=ExperimentStatus.COUNTEREXAMPLE_FOUND,
            verification_level=witness.verification_level,
            score_delta=-1.0,
            input_data={
                "target_candidate_identity": target.metadata.get("candidate_identity"),
                "source_hypothesis_id": witness.source_hypothesis_id,
            },
            output_data={
                "candidate_counterexample_validated": True,
                "claim_support": False,
                "cross_candidate_contradiction": True,
                "derived_evidence": True,
                "compute_units": 0,
                "falsified_obligations": falsified,
                "source_hypothesis_id": witness.source_hypothesis_id,
                "source_experiment_ids": list(witness.source_experiment_ids),
                "containment_reason": decision.reason,
                "containment_certificate": decision.certificate,
                "witness_certificate": witness.certificate,
            },
            counterexample=counterexample,
            notes=(
                "A tool-validated concrete solution from a competing candidate lies outside "
                "this candidate, so its completeness claim is refuted."
            ),
        )


def _typed(hypothesis: Hypothesis) -> TypedCandidate | None:
    return typed_candidate_from_metadata(
        hypothesis.metadata,
        candidate_answer=hypothesis.candidate_answer,
        candidate_kind=hypothesis.candidate_kind,
        fallback_claim=hypothesis.claim,
    )


def _witness_belongs_to_source_candidate(
    source: TypedCandidate,
    kind: str,
    payload: dict[str, Any],
) -> bool:
    """Reject stale/forged witness payloads before they can refute another candidate."""

    if kind == "integer_solution":
        value = payload.get("value")
        return (
            source.representation is TypedCandidateRepresentation.INTEGER_SET
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value in source.integer_values
        )

    if kind == "formula_value":
        if source.representation is not TypedCandidateRepresentation.FORMULA:
            return False
        decision = _formula_value_containment_from_payload(source, payload)
        return decision.outside is False

    if kind == "function_solution":
        if source.representation is not TypedCandidateRepresentation.FUNCTION_FAMILY_SET:
            return False
        expression = payload.get("expression")
        variable = payload.get("variable")
        if not isinstance(expression, str) or not isinstance(variable, str):
            return False
        claimed_source_family = payload.get("source_family")
        for family in source.families:
            if (
                isinstance(claimed_source_family, str)
                and claimed_source_family != family.expression
            ):
                continue
            membership, _, _ = _function_family_membership(
                family,
                witness_expression=expression,
                witness_variable=variable,
                preferred_assignment=payload.get("parameters"),
            )
            if membership is True:
                return True
        return False

    return False


def _formula_value_containment(
    target: TypedCandidate,
    witness: CandidateExistenceWitness,
) -> CandidateContainmentDecision:
    return _formula_value_containment_from_payload(target, witness.payload)


def _formula_value_containment_from_payload(
    target: TypedCandidate,
    payload: dict[str, Any],
) -> CandidateContainmentDecision:
    if target.representation is not TypedCandidateRepresentation.FORMULA:
        return CandidateContainmentDecision(
            outside=None,
            reason="target_is_not_formula_candidate",
            certificate={"supported": False},
        )
    assignment = payload.get("assignment")
    actual_raw = payload.get("value")
    if not isinstance(assignment, dict) or isinstance(actual_raw, bool):
        return CandidateContainmentDecision(
            outside=None,
            reason="malformed_formula_value_witness",
            certificate={"supported": False},
        )
    formula_text = target.formula_expression
    if not isinstance(formula_text, str):
        return CandidateContainmentDecision(
            outside=None,
            reason="formula_expression_missing",
            certificate={"supported": False},
        )
    if set(assignment) != set(target.formula_variables):
        return CandidateContainmentDecision(
            outside=None,
            reason="formula_witness_assignment_does_not_cover_variables",
            certificate={
                "supported": False,
                "expected_variables": list(target.formula_variables),
                "assignment_variables": sorted(str(key) for key in assignment),
            },
        )
    try:
        expression = safe_parse_typed_expression(formula_text)
        substitutions = {
            sp.Symbol(str(name), real=True): sp.Rational(value)
            for name, value in assignment.items()
        }
        predicted = sp.simplify(expression.subs(substitutions))
        actual = sp.Rational(actual_raw)
        if predicted.free_symbols:
            raise ValueError("formula witness left free symbols")
        difference = sp.simplify(predicted - actual)
    except Exception:
        return CandidateContainmentDecision(
            outside=None,
            reason="formula_value_symbolic_check_failed",
            certificate={"supported": False},
        )
    included = difference == 0
    return CandidateContainmentDecision(
        outside=not included,
        reason=(
            "validated_formula_value_matches_candidate"
            if included
            else "validated_formula_value_refutes_candidate"
        ),
        certificate={
            "method": "exact_formula_evaluation",
            "assignment": {str(key): str(value) for key, value in sorted(assignment.items())},
            "predicted": sp.sstr(predicted),
            "actual": sp.sstr(actual),
            "included": included,
        },
    )


def _function_family_membership(
    family: TypedFunctionFamily,
    *,
    witness_expression: str,
    witness_variable: str,
    preferred_assignment: Any = None,
) -> tuple[bool | None, str | None, dict[str, Any]]:
    """Prove membership/non-membership only for bounded exact algebraic cases.

    Parameter-free identity, explicit source specializations, constant coefficient
    contradictions, and linear coefficient systems are handled exactly.  Nonlinear or
    underdetermined parameter systems remain unknown rather than becoming a syntactic guess.
    """

    certificate: dict[str, Any] = {
        "family": family.expression,
        "method": "coefficient_membership",
    }
    try:
        common_variable = sp.Symbol(witness_variable, real=True)
        witness = safe_parse_typed_expression(
            witness_expression,
            preferred_variable=witness_variable,
        )
        family_variable = sp.Symbol(family.variable, real=True)
        target = safe_parse_typed_expression(
            family.expression,
            preferred_variable=family.variable,
        ).subs(family_variable, common_variable)
        parameter_symbols = [sp.Symbol(name, real=True) for name in family.parameters]
        difference = sp.expand(target - witness)
    except Exception as exc:
        certificate.update({"supported": False, "error": type(exc).__name__})
        return None, None, certificate

    if preferred_assignment is not None:
        if not isinstance(preferred_assignment, dict):
            certificate.update({"supported": False, "reason": "malformed_assignment"})
            return None, None, certificate
        if parameter_assignment_satisfies(family, preferred_assignment):
            try:
                substitutions = {
                    sp.Symbol(name, real=True): sp.Rational(value)
                    for name, value in preferred_assignment.items()
                }
                specialized = sp.simplify(difference.subs(substitutions))
                if specialized == 0:
                    certificate.update(
                        {
                            "supported": True,
                            "assignment": {
                                str(key): str(value)
                                for key, value in sorted(preferred_assignment.items())
                            },
                        }
                    )
                    return True, family.expression, certificate
            except Exception:
                pass

    if not parameter_symbols:
        equal = sp.simplify(difference) == 0
        certificate.update({"supported": True, "parameter_free": True, "equal": equal})
        return equal, family.expression if equal else None, certificate

    try:
        polynomial = sp.Poly(difference, common_variable)
    except Exception:
        certificate.update({"supported": False, "reason": "non_polynomial_in_function_variable"})
        return None, None, certificate

    equations = [sp.expand(coefficient) for coefficient in polynomial.all_coeffs()]
    nonzero_constants = [
        coefficient
        for coefficient in equations
        if not (coefficient.free_symbols & set(parameter_symbols))
        and sp.simplify(coefficient) != 0
    ]
    if nonzero_constants:
        certificate.update(
            {
                "supported": True,
                "constant_coefficient_contradictions": [
                    sp.sstr(item) for item in nonzero_constants
                ],
            }
        )
        return False, None, certificate

    if all(sp.simplify(equation) == 0 for equation in equations):
        assignments = parameter_assignments(family, max_assignments=1)
        if assignments:
            certificate.update({"supported": True, "identity_for_all_parameters": True})
            return True, family.expression, certificate
        certificate.update({"supported": False, "reason": "family_constraints_have_no_witness"})
        return None, None, certificate

    try:
        matrix, vector = sp.linear_eq_to_matrix(equations, parameter_symbols)
        solution_set = sp.linsolve((matrix, vector), parameter_symbols)
    except Exception:
        certificate.update({"supported": False, "reason": "nonlinear_parameter_system"})
        return None, None, certificate

    if solution_set is sp.EmptySet:
        certificate.update({"supported": True, "linear_solution_set": "EmptySet"})
        return False, None, certificate

    solutions = list(solution_set)
    if len(solutions) != 1:
        certificate.update({"supported": False, "reason": "non_singleton_linear_solution_set"})
        return None, None, certificate
    values = solutions[0]
    if any(value.free_symbols for value in values):
        # Try admitted exact samples; a match proves membership, but failure of a finite sample is
        # not a proof of non-membership.
        for assignment in parameter_assignments(family):
            substitutions = {
                sp.Symbol(name, real=True): value for name, value in assignment.items()
            }
            if sp.simplify(difference.subs(substitutions)) == 0:
                certificate.update(
                    {
                        "supported": True,
                        "sampled_exact_membership_assignment": {
                            name: sp.sstr(value) for name, value in assignment.items()
                        },
                    }
                )
                return True, family.expression, certificate
        certificate.update({"supported": False, "reason": "underdetermined_linear_system"})
        return None, None, certificate

    exact_assignment = {
        name: value for name, value in zip(family.parameters, values, strict=True)
    }
    if parameter_assignment_satisfies(family, exact_assignment):
        certificate.update(
            {
                "supported": True,
                "exact_assignment": {
                    name: sp.sstr(value) for name, value in exact_assignment.items()
                },
            }
        )
        return True, family.expression, certificate
    certificate.update(
        {
            "supported": True,
            "linear_solution_violates_constraints": {
                name: sp.sstr(value) for name, value in exact_assignment.items()
            },
        }
    )
    return False, None, certificate


def _digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def candidate_refutation_target_count(
    source: Hypothesis,
    candidates: Iterable[Hypothesis],
) -> int:
    """Return how many competing candidates are exact structural subsets of ``source``.

    This is a scheduling hint only.  It never refutes a candidate and never contributes evidence.
    The relation is emitted only when it is exact from the admitted typed representations (finite
    integer sets or exact unions of canonical function-family records).  Unknown containment stays
    unknown, so a priority hint cannot become mathematical evidence by accident.
    """

    source_candidate = typed_candidate_from_metadata(
        source.metadata,
        candidate_answer=source.candidate_answer,
        candidate_kind=source.candidate_kind,
        fallback_claim=source.claim,
    )
    if source_candidate is None:
        return 0
    source_identity, _ = candidate_identity_for_hypothesis(source)
    count = 0
    for target in candidates:
        if target.id == source.id or target.status in {
            HypothesisStatus.REFUTED,
            HypothesisStatus.DEPRECATED,
        }:
            continue
        target_candidate = typed_candidate_from_metadata(
            target.metadata,
            candidate_answer=target.candidate_answer,
            candidate_kind=target.candidate_kind,
            fallback_claim=target.claim,
        )
        if target_candidate is None:
            continue
        target_identity, _ = candidate_identity_for_hypothesis(target)
        if source_identity == target_identity:
            continue
        if _is_exact_strict_candidate_superset(source_candidate, target_candidate):
            count += 1
    return count


def _is_exact_strict_candidate_superset(
    source: TypedCandidate,
    target: TypedCandidate,
) -> bool:
    if source.representation is not target.representation:
        return False
    if source.representation is TypedCandidateRepresentation.INTEGER_SET:
        source_values = set(source.integer_values)
        target_values = set(target.integer_values)
        return target_values < source_values
    if source.representation is TypedCandidateRepresentation.FUNCTION_FAMILY_SET:
        source_families = {_canonical_family_key(item) for item in source.families}
        target_families = {_canonical_family_key(item) for item in target.families}
        return target_families < source_families
    return False


def _canonical_family_key(family: TypedFunctionFamily) -> tuple[object, ...]:
    return (
        family.function_name,
        family.variable,
        family.canonical_expression,
        tuple(family.parameters),
        tuple(family.canonical_constraints),
        family.family_kind,
    )
