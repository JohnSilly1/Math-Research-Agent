from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Iterable

import sympy as sp

from math_research_agent.core.schemas import (
    AbsenceInvariant,
    ClosureBackendDiagnostic,
    ClosureBackendStatus,
    ProblemSpec,
    ProblemTaskKind,
    TypedCandidate,
    TypedCandidateRepresentation,
    VerificationLevel,
)


class ClosureBackendError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class PolynomialRelation:
    operator: str
    residual: sp.Expr
    source_text: str


@dataclass(frozen=True, slots=True)
class NumericDomainSpec:
    base: str
    qualifier: str | None = None

    @property
    def supported(self) -> bool:
        return self.base in {"integer", "real"}


@dataclass(frozen=True, slots=True)
class AlgebraicConstraintIR:
    """Conservative necessary-constraint IR for exact absence backends.

    ``relations`` may intentionally omit source conditions.  That is safe for proving that the
    *complement* is empty, because weakening the source only enlarges the search space.  It is
    **not** safe for proving candidate sufficiency.  ``source_constraint_complete`` therefore
    records a separate, stricter fact: every source-side condition in the supported canonical
    grammar was translated.  Positive candidate verification must require that bit.
    """

    variable_name: str
    domain: str
    relations: tuple[PolynomialRelation, ...]
    source_fragment: str | None
    source_digest: str
    problem_binding_digest: str
    extraction_reason: str
    source_constraint_complete: bool = False
    source_coverage_reason: str = "source_coverage_not_established"

    @property
    def equality_residuals(self) -> tuple[sp.Expr, ...]:
        return tuple(item.residual for item in self.relations if item.operator == "eq")

    @property
    def has_order_constraints(self) -> bool:
        return any(item.operator in {"lt", "le", "gt", "ge"} for item in self.relations)

    @property
    def has_non_equality_constraints(self) -> bool:
        return any(item.operator != "eq" for item in self.relations)


def problem_binding_digest(problem: ProblemSpec) -> str:
    """Bind solver evidence to the immutable semantics actually used by the backend.

    Raw problem text alone is insufficient once the benchmark/caller can attach authoritative
    semantic conventions or a deterministic research contract.  The digest intentionally excludes
    analyzer prose fields such as ``assumptions`` and ``constraints`` because those may contain
    LLM interpretations; only source text plus deterministic verifier policy is authoritative here.
    """

    contract = problem.research_contract
    payload = {
        "original_text": problem.original_text,
        "task_kind": problem.task_kind.value,
        "semantic_conventions": problem.semantic_conventions.model_dump(mode="json"),
        "research_contract": (
            {
                "task_kind": contract.task_kind.value,
                "requires_concrete_answer": contract.requires_concrete_answer,
                "required_obligations": list(contract.required_obligations),
                "search_variables": list(contract.search_variables),
                "target_function": contract.target_function,
                "objective_direction": contract.objective_direction,
                "side_conditions": [
                    item.model_dump(mode="json") for item in contract.side_conditions
                ],
            }
            if contract is not None
            else None
        ),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def candidate_binding_digest(typed_candidate: TypedCandidate) -> str:
    payload = json.dumps(
        typed_candidate.canonical_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def algebraic_ir_digest(ir: AlgebraicConstraintIR) -> str:
    payload = {
        "variable": ir.variable_name,
        "domain": ir.domain,
        "source_digest": ir.source_digest,
        "problem_binding_digest": ir.problem_binding_digest,
        "source_constraint_complete": ir.source_constraint_complete,
        "source_coverage_reason": ir.source_coverage_reason,
        "relations": [
            {"operator": item.operator, "residual": sp.sstr(item.residual)}
            for item in ir.relations
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class AlgebraicConstraintIRBuilder:
    """Build a small exact polynomial IR without evaluating model-produced code.

    The builder is not an inference engine. It only translates an explicitly stated source
    condition into polynomial atoms. Unsupported syntax is rejected instead of guessed.
    """

    _FORBIDDEN_SOURCE_TOKENS = (
        "floor",
        "\\lfloor",
        "ceil",
        "\\sum",
        " sum ",
        "function",
        "bijection",
        "permutation",
        "log(",
        "sin(",
        "cos(",
        "tan(",
        "sqrt",
        "\\sqrt",
        "abs(",
    )

    def __init__(
        self,
        *,
        max_degree: int = 16,
        max_terms: int = 256,
        max_expression_chars: int = 2_000,
        max_relations: int = 32,
    ) -> None:
        self.max_degree = max_degree
        self.max_terms = max_terms
        self.max_expression_chars = max_expression_chars
        self.max_relations = max_relations

    def build(
        self,
        problem: ProblemSpec,
        typed_candidate: TypedCandidate,
        invariants: Iterable[AbsenceInvariant] = (),
    ) -> tuple[AlgebraicConstraintIR | None, str]:
        if typed_candidate.representation is not TypedCandidateRepresentation.INTEGER_SET:
            return None, "candidate_representation_not_finite_integer_set"
        return self.build_source(problem, invariants)

    def build_source(
        self,
        problem: ProblemSpec,
        invariants: Iterable[AbsenceInvariant] = (),
    ) -> tuple[AlgebraicConstraintIR | None, str]:
        """Translate only immutable source/verified invariants, without needing a candidate.

        Candidate generation may reuse this source-bound IR, but the resulting candidate is still
        untrusted until normal TypedCandidate admission and downstream verification.  Keeping one
        parser prevents the generator and the proof backend from silently disagreeing about the
        equation they are solving.
        """
        if problem.task_kind not in {
            ProblemTaskKind.FIND_ALL,
            ProblemTaskKind.CLASSIFY,
            ProblemTaskKind.SOLVE_EQUATION,
        }:
            return None, "task_kind_not_algebraic_classification"
        contract = problem.research_contract
        if contract is None or len(contract.search_variables) != 1:
            return None, "requires_exactly_one_declared_search_variable"
        variable_name = contract.search_variables[0]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", variable_name):
            return None, "unsafe_or_unsupported_search_variable"

        domain_spec = _infer_numeric_domain_spec(problem, variable_name)
        domain = domain_spec.base
        if not domain_spec.supported:
            return None, "numeric_domain_not_explicitly_certified"

        source_digest = hashlib.sha256(problem.original_text.encode("utf-8")).hexdigest()
        binding_digest = problem_binding_digest(problem)
        source_fragment = _extract_source_constraint_fragment(problem.original_text)
        relations: list[PolynomialRelation] = []
        extraction_reason = "verified_invariants_only"
        parsed_source_fragment = False

        domain_relation = _domain_qualifier_relation(domain_spec, variable_name)
        if domain_relation is not None:
            relations.append(domain_relation)

        if source_fragment is not None:
            lowered = f" {source_fragment.lower()} "
            if not any(token in lowered for token in self._FORBIDDEN_SOURCE_TOKENS):
                parsed, reason = self._parse_fragment(source_fragment, variable_name, domain)
                if parsed is not None:
                    if len(relations) + len(parsed) > self.max_relations:
                        return None, "source_relation_count_limit_exceeded"
                    relations.extend(parsed)
                    parsed_source_fragment = True
                    extraction_reason = "conservative_source_relation_translation"
                else:
                    extraction_reason = f"source_relation_skipped:{reason}"
            else:
                extraction_reason = "source_relation_skipped:non_polynomial_construct"

        source_constraint_complete, source_coverage_reason = _source_constraint_coverage(
            problem.original_text,
            variable_name=variable_name,
            domain_spec=domain_spec,
            source_fragment=source_fragment,
            fragment_parsed=parsed_source_fragment,
        )

        # A verified exact polynomial invariant is also a necessary condition. We currently only
        # accept explicitly structured residual certificates; prose is never reparsed here.
        for invariant in invariants:
            if not invariant.verified or invariant.verification_level < VerificationLevel.SYMBOLIC:
                continue
            certificate = invariant.certificate
            if certificate.get("method") not in {
                "sympy_solveset_exact",
                "groebner_necessary_relation",
            }:
                continue
            # Verified does not mean transferable across problems.  A stale/cache-injected
            # invariant must be cryptographically bound to this immutable source and variable
            # before it may *add* a solver constraint; otherwise a valid theorem about another
            # problem could manufacture UNSAT here.
            if certificate.get("source_digest") != source_digest:
                continue
            if certificate.get("problem_binding_digest") != binding_digest:
                continue
            if certificate.get("variable") != variable_name:
                continue
            residual_text = certificate.get("residual")
            if not isinstance(residual_text, str) or not residual_text.strip():
                continue
            relation = self._parse_internal_residual(
                residual_text,
                variable_name=variable_name,
                domain=domain,
            )
            if relation is not None and all(
                sp.sstr(existing.residual) != sp.sstr(relation.residual)
                for existing in relations
            ):
                if len(relations) >= self.max_relations:
                    break
                relations.append(relation)

        # An invariant-only IR with no relation is useful to SMT when verified modular
        # constraints are available. It cannot help Groebner and cannot itself prove anything.
        return (
            AlgebraicConstraintIR(
                variable_name=variable_name,
                domain=domain,
                relations=tuple(relations),
                source_fragment=source_fragment,
                source_digest=source_digest,
                problem_binding_digest=binding_digest,
                extraction_reason=extraction_reason,
                source_constraint_complete=source_constraint_complete,
                source_coverage_reason=source_coverage_reason,
            ),
            extraction_reason,
        )

    def _parse_fragment(
        self,
        fragment: str,
        variable_name: str,
        domain: str,
    ) -> tuple[list[PolynomialRelation] | None, str]:
        del domain
        normalized = _normalize_relation_text(fragment)
        if len(normalized) > self.max_expression_chars:
            return None, "source_relation_too_long"
        if re.search(r"\bor\b", normalized, flags=re.IGNORECASE):
            return None, "source_disjunction_requires_explicit_branch_ir"
        clauses = [item.strip() for item in re.split(r"\band\b|&&", normalized, flags=re.I)]
        if not clauses or any(not item for item in clauses):
            return None, "empty_relation_clause"
        relations: list[PolynomialRelation] = []
        for clause in clauses:
            relation, reason = self._parse_relation(clause, variable_name)
            if relation is None:
                return None, reason
            relations.append(relation)
        return relations, "ok"

    def _parse_internal_residual(
        self,
        residual_text: str,
        *,
        variable_name: str,
        domain: str,
    ) -> PolynomialRelation | None:
        del domain
        try:
            residual = _parse_polynomial_ast(
                residual_text,
                variable_name=variable_name,
                max_degree=self.max_degree,
                max_terms=self.max_terms,
                max_chars=self.max_expression_chars,
            )
        except (ClosureBackendError, SyntaxError, ValueError, TypeError):
            return None
        return PolynomialRelation(
            operator="eq",
            residual=residual,
            source_text="verified_invariant_residual",
        )

    def _parse_relation(
        self,
        clause: str,
        variable_name: str,
    ) -> tuple[PolynomialRelation | None, str]:
        matches = list(re.finditer(r"<=|>=|!=|==|=|<|>", clause))
        if len(matches) != 1:
            return None, "relation_must_contain_exactly_one_comparison"
        match = matches[0]
        lhs_text = clause[: match.start()].strip()
        rhs_text = clause[match.end() :].strip().rstrip(".;")
        if not lhs_text or not rhs_text:
            return None, "relation_side_empty"
        operator = {
            "=": "eq",
            "==": "eq",
            "!=": "ne",
            "<": "lt",
            "<=": "le",
            ">": "gt",
            ">=": "ge",
        }[match.group(0)]
        try:
            lhs = _parse_polynomial_ast(
                lhs_text,
                variable_name=variable_name,
                max_degree=self.max_degree,
                max_terms=self.max_terms,
                max_chars=self.max_expression_chars,
            )
            rhs = _parse_polynomial_ast(
                rhs_text,
                variable_name=variable_name,
                max_degree=self.max_degree,
                max_terms=self.max_terms,
                max_chars=self.max_expression_chars,
            )
            residual = _validate_polynomial(
                lhs - rhs,
                sp.Symbol(variable_name),
                max_degree=self.max_degree,
                max_terms=self.max_terms,
            )
        except (ClosureBackendError, SyntaxError, ValueError, TypeError):
            return None, "relation_is_not_a_supported_polynomial_atom"
        return (
            PolynomialRelation(
                operator=operator,
                residual=residual,
                source_text=clause,
            ),
            "ok",
        )


def _independent_univariate_complement_check(
    equalities: tuple[sp.Expr, ...],
    *,
    variable_name: str,
    candidate_values: list[int],
) -> dict[str, Any]:
    """Independently confirm the one-variable absence claim by gcd/square-free divisibility.

    This is not a second search engine.  It is a verifier for the proof-producing Groebner path.
    For univariate equalities, common complex zeros are exactly the zeros of the polynomial gcd.
    Every common zero lies in the finite candidate set iff the square-free part of that gcd divides
    the candidate polynomial Π(x-c).  The check uses a different algebraic route than the worker's
    Rabinowitsch Groebner computation, so a single worker/result-envelope bug cannot promote
    completeness by itself.
    """
    symbol = sp.Symbol(variable_name)
    polynomials = [sp.Poly(item, symbol, domain=sp.QQ) for item in equalities]
    common = polynomials[0]
    for polynomial in polynomials[1:]:
        common = sp.gcd(common, polynomial)
    if common.is_zero:
        return {
            "closed": False,
            "method": "univariate_gcd_squarefree_divisibility",
            "reason": "all source equalities are identically zero",
        }
    if common.degree() == 0:
        return {
            "closed": True,
            "method": "univariate_gcd_squarefree_divisibility",
            "common_gcd": sp.sstr(common.as_expr()),
            "squarefree_gcd": "1",
            "remainder": "0",
        }
    squarefree = sp.Poly(sp.sqf_part(common.as_expr()), symbol, domain=sp.QQ).monic()
    complement = sp.Poly(sp.Integer(1), symbol, domain=sp.QQ)
    for value in candidate_values:
        complement *= sp.Poly(symbol - sp.Integer(value), symbol, domain=sp.QQ)
    remainder = complement.rem(squarefree)
    return {
        "closed": bool(remainder.is_zero),
        "method": "univariate_gcd_squarefree_divisibility",
        "common_gcd": sp.sstr(common.monic().as_expr()),
        "squarefree_gcd": sp.sstr(squarefree.as_expr()),
        "remainder": sp.sstr(remainder.as_expr()),
    }


class GroebnerComplementBackend:
    """Prove candidate-complement emptiness via a Groebner unit-ideal certificate.

    Only UNSAT is proof-producing. The computation is performed in a subprocess so a hard
    timeout can terminate pathological Buchberger workloads. The ideal is solved over QQ's
    algebraic closure semantics: if the system has no complex solution, then it certainly has no
    real or integer solution. SAT/non-unit results are never promoted to existence evidence.
    """

    name = "sympy_groebner_complement"

    def __init__(
        self,
        *,
        enabled: bool = True,
        timeout_seconds: float = 3.0,
        max_basis_chars: int = 20_000,
        max_candidate_values: int = 128,
        max_candidate_integer_digits: int = 100,
    ) -> None:
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        self.max_basis_chars = max_basis_chars
        self.max_candidate_values = max_candidate_values
        self.max_candidate_integer_digits = max_candidate_integer_digits

    def run(
        self,
        ir: AlgebraicConstraintIR | None,
        typed_candidate: TypedCandidate,
        *,
        timeout_seconds: float | None = None,
    ) -> ClosureBackendDiagnostic:
        started = time.perf_counter()
        effective_timeout = max(0.01, min(self.timeout_seconds, timeout_seconds)) if timeout_seconds is not None else self.timeout_seconds
        if not self.enabled:
            return self._result(
                ClosureBackendStatus.UNAVAILABLE,
                started,
                "Groebner backend disabled by configuration.",
            )
        if ir is None:
            return self._result(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "No conservative algebraic constraint IR is available.",
            )
        if typed_candidate.representation is not TypedCandidateRepresentation.INTEGER_SET:
            return self._result(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "Groebner complement encoding currently requires a finite integer-set candidate.",
            )
        if len(set(typed_candidate.integer_values)) > self.max_candidate_values:
            return self._result(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                f"Candidate complement has more than {self.max_candidate_values} values; refusing an unbounded elimination polynomial.",
            )
        if any(
            len(str(abs(value))) > self.max_candidate_integer_digits
            for value in typed_candidate.integer_values
        ):
            return self._result(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "Candidate contains an integer literal larger than the exact-closure safety limit.",
            )
        if not ir.relations:
            return self._result(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "No source-entailed polynomial equality is available.",
            )
        if ir.has_non_equality_constraints:
            return self._result(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "Order/disequality atoms are delegated to SMT; Groebner will not reinterpret them.",
            )
        equalities = ir.equality_residuals
        if not equalities:
            return self._result(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "No polynomial equality is available.",
            )

        symbol = sp.Symbol(ir.variable_name)
        # Cross the subprocess boundary as exact rational coefficient vectors rather than
        # expression strings. The child therefore never reparses even our own canonical SymPy
        # text, which removes a second parser/trust boundary from the proof-producing path.
        payload = {
            "variable": ir.variable_name,
            "equality_coefficients": [
                _rational_coefficient_payload(sp.Poly(item, symbol, domain=sp.QQ))
                for item in equalities
            ],
            "candidate_values": sorted(set(typed_candidate.integer_values)),
            "max_basis_chars": self.max_basis_chars,
        }
        status, worker_data, reason = _run_groebner_isolated(
            payload,
            timeout_seconds=effective_timeout,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        if status == "timeout":
            return ClosureBackendDiagnostic(
                backend=self.name,
                status=ClosureBackendStatus.TIMEOUT,
                exact=False,
                elapsed_ms=elapsed_ms,
                reason=reason,
                certificate={
                    "method": "groebner_unit_ideal_rabinowitsch",
                    "hard_timeout_enforced": True,
                    "timeout_seconds": effective_timeout,
                    "source_digest": ir.source_digest,
                    "problem_binding_digest": ir.problem_binding_digest,
                },
            )
        if status == "error":
            return ClosureBackendDiagnostic(
                backend=self.name,
                status=ClosureBackendStatus.ERROR,
                exact=False,
                elapsed_ms=elapsed_ms,
                reason=reason,
                certificate={
                    "method": "groebner_unit_ideal_rabinowitsch",
                    "source_digest": ir.source_digest,
                    "problem_binding_digest": ir.problem_binding_digest,
                },
            )

        closed = bool(worker_data.get("unit_ideal"))
        independent = _independent_univariate_complement_check(
            equalities,
            variable_name=ir.variable_name,
            candidate_values=sorted(set(typed_candidate.integer_values)),
        )
        independently_closed = independent.get("closed") is True
        if closed != independently_closed:
            return ClosureBackendDiagnostic(
                backend=self.name,
                status=ClosureBackendStatus.ERROR,
                exact=False,
                elapsed_ms=elapsed_ms,
                reason=(
                    "Groebner worker and independent univariate algebra checker disagree; "
                    "refusing to promote either result."
                ),
                certificate={
                    "method": "groebner_unit_ideal_rabinowitsch",
                    "worker_unit_ideal": closed,
                    "independent_checker": independent,
                    "source_digest": ir.source_digest,
                    "problem_binding_digest": ir.problem_binding_digest,
                    "candidate_binding_digest": candidate_binding_digest(typed_candidate),
                    "ir_digest": algebraic_ir_digest(ir),
                    "cross_check_agreement": False,
                },
            )
        basis_text = json_safe_basis(
            worker_data.get("basis", []), max_chars=self.max_basis_chars
        )
        certificate = {
            "method": "groebner_unit_ideal_rabinowitsch",
            "solver": "sympy.groebner",
            "sympy_version": sp.__version__,
            "variable": ir.variable_name,
            "target_domain": ir.domain,
            "equalities": [sp.sstr(item) for item in equalities],
            "candidate_values": sorted(set(typed_candidate.integer_values)),
            "candidate_complement_encoding": "product(x-c_i) != 0",
            "rabinowitsch_encoding": "u*product(x-c_i)-1 = 0",
            "unit_ideal": closed,
            "complement_empty": closed,
            "independent_checker": independent,
            "cross_check_agreement": True,
            "domain_transfer": (
                "unit ideal over QQ-algebraic-closure search implies no complex solution; "
                "therefore no real/integer solution"
            ),
            "sat_result_is_never_proof": True,
            "source_digest": ir.source_digest,
            "problem_binding_digest": ir.problem_binding_digest,
            "candidate_binding_digest": candidate_binding_digest(typed_candidate),
            "ir_digest": algebraic_ir_digest(ir),
            "source_fragment": ir.source_fragment,
            "ir_extraction_reason": ir.extraction_reason,
            "basis": basis_text,
            "basis_truncated": bool(worker_data.get("basis_truncated")),
            "basis_polynomial_count": int(worker_data.get("basis_polynomial_count", 0)),
            "basis_digest": str(worker_data.get("basis_digest", "")),
            "hard_timeout_enforced": True,
            "timeout_seconds": effective_timeout,
        }
        return ClosureBackendDiagnostic(
            backend=self.name,
            status=(
                ClosureBackendStatus.CLOSED
                if closed
                else ClosureBackendStatus.NOT_CLOSED
            ),
            exact=closed,
            verification_level=(
                VerificationLevel.SYMBOLIC if closed else VerificationLevel.UNCHECKED
            ),
            elapsed_ms=elapsed_ms,
            reason=(
                "Groebner basis contains a nonzero constant, so the candidate complement is empty."
                if closed
                else "Groebner basis is not the unit ideal; no absence conclusion is drawn."
            ),
            certificate=certificate,
        )

    def _result(
        self,
        status: ClosureBackendStatus,
        started: float,
        reason: str,
    ) -> ClosureBackendDiagnostic:
        return ClosureBackendDiagnostic(
            backend=self.name,
            status=status,
            exact=False,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            reason=reason,
        )


class Z3SMTComplementBackend:
    """Optional SMT branch-and-close backend.

    Z3 is an optional runtime dependency. Only ``unsat`` produces a completeness certificate;
    ``sat`` and ``unknown`` are diagnostic outcomes and never prove or refute the candidate.
    """

    name = "z3_smt_complement"

    def __init__(
        self,
        *,
        enabled: bool = True,
        timeout_seconds: float = 3.0,
        max_candidate_values: int = 512,
        max_candidate_integer_digits: int = 100,
    ) -> None:
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        self.max_candidate_values = max_candidate_values
        self.max_candidate_integer_digits = max_candidate_integer_digits

    @staticmethod
    def available() -> bool:
        return importlib.util.find_spec("z3") is not None

    def run(
        self,
        ir: AlgebraicConstraintIR | None,
        typed_candidate: TypedCandidate,
        invariants: Iterable[AbsenceInvariant],
        *,
        timeout_seconds: float | None = None,
    ) -> ClosureBackendDiagnostic:
        started = time.perf_counter()
        effective_timeout = max(0.01, min(self.timeout_seconds, timeout_seconds)) if timeout_seconds is not None else self.timeout_seconds
        if not self.enabled:
            return self._simple(
                ClosureBackendStatus.UNAVAILABLE,
                started,
                "SMT backend disabled by configuration.",
            )
        if not self.available():
            return self._simple(
                ClosureBackendStatus.UNAVAILABLE,
                started,
                "z3-solver is not installed; SMT closure is unavailable, not silently emulated.",
                certificate={"optional_dependency": "z3-solver>=4.13"},
            )
        if ir is None:
            return self._simple(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "No conservative numeric-domain IR is available.",
            )
        if typed_candidate.representation is not TypedCandidateRepresentation.INTEGER_SET:
            return self._simple(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "SMT complement encoding currently requires a finite integer-set candidate.",
            )
        if len(set(typed_candidate.integer_values)) > self.max_candidate_values:
            return self._simple(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                f"Candidate complement has more than {self.max_candidate_values} values; refusing an oversized SMT branch set.",
            )
        if any(
            len(str(abs(value))) > self.max_candidate_integer_digits
            for value in typed_candidate.integer_values
        ):
            return self._simple(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "Candidate contains an integer literal larger than the SMT safety limit.",
            )
        if ir.domain not in {"integer", "real"}:
            return self._simple(
                ClosureBackendStatus.UNSUPPORTED,
                started,
                "SMT backend requires an explicitly certified integer or real domain.",
            )

        try:
            import z3  # type: ignore[import-not-found]

            solver = z3.Solver()
            solver.set(timeout=max(1, int(effective_timeout * 1000)))
            symbol = z3.Int(ir.variable_name) if ir.domain == "integer" else z3.Real(ir.variable_name)
            symbol_map = {ir.variable_name: symbol}
            tracked_labels: list[str] = []

            def track(expr: Any, label: str) -> None:
                tag = z3.Bool(label)
                solver.assert_and_track(expr, tag)
                tracked_labels.append(label)

            for index, relation in enumerate(ir.relations):
                residual = _sympy_to_z3(relation.residual, symbol_map, z3)
                constraint = {
                    "eq": residual == 0,
                    "ne": residual != 0,
                    "lt": residual < 0,
                    "le": residual <= 0,
                    "gt": residual > 0,
                    "ge": residual >= 0,
                }[relation.operator]
                track(constraint, f"src_{index}")

            if ir.domain == "integer":
                modular_index = 0
                for invariant in invariants:
                    modular = _verified_modular_constraint(
                        invariant,
                        variable_name=ir.variable_name,
                        expected_source_digest=ir.source_digest,
                        expected_problem_binding_digest=ir.problem_binding_digest,
                    )
                    if modular is None:
                        continue
                    modulus, residues = modular
                    disjuncts = [symbol % modulus == value for value in residues]
                    track(
                        z3.Or(*disjuncts) if disjuncts else z3.BoolVal(False),
                        f"inv_mod_{modular_index}",
                    )
                    modular_index += 1

            candidate_values = sorted(set(typed_candidate.integer_values))
            for index, value in enumerate(candidate_values):
                track(symbol != value, f"candidate_complement_{index}")

            if not tracked_labels:
                return self._simple(
                    ClosureBackendStatus.UNSUPPORTED,
                    started,
                    "No SMT constraints were available after conservative translation.",
                )

            result = solver.check()
            elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
            if result == z3.unsat:
                core = sorted(str(item) for item in solver.unsat_core())
                return ClosureBackendDiagnostic(
                    backend=self.name,
                    status=ClosureBackendStatus.CLOSED,
                    exact=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                    elapsed_ms=elapsed_ms,
                    reason="Z3 proved the candidate-complement constraint system UNSAT.",
                    certificate={
                        "method": "smt_unsat_candidate_complement",
                        "solver": "z3",
                        "solver_version": z3.get_version_string(),
                        "target_domain": ir.domain,
                        "variable": ir.variable_name,
                        "candidate_values": candidate_values,
                        "complement_empty": True,
                        "unsat_core": core,
                        "assertion_count": len(tracked_labels),
                        "source_digest": ir.source_digest,
                        "problem_binding_digest": ir.problem_binding_digest,
                        "candidate_binding_digest": candidate_binding_digest(typed_candidate),
                        "ir_digest": algebraic_ir_digest(ir),
                        "source_fragment": ir.source_fragment,
                        "ir_extraction_reason": ir.extraction_reason,
                        "only_unsat_is_proof_producing": True,
                        "timeout_seconds": effective_timeout,
                    },
                )
            if result == z3.unknown:
                return ClosureBackendDiagnostic(
                    backend=self.name,
                    status=ClosureBackendStatus.NOT_CLOSED,
                    exact=False,
                    elapsed_ms=elapsed_ms,
                    reason=f"Z3 returned unknown: {solver.reason_unknown()}",
                    certificate={
                        "method": "smt_candidate_complement",
                        "solver": "z3",
                        "result": "unknown",
                        "complement_empty": False,
                        "only_unsat_is_proof_producing": True,
                    },
                )
            return ClosureBackendDiagnostic(
                backend=self.name,
                status=ClosureBackendStatus.NOT_CLOSED,
                exact=False,
                elapsed_ms=elapsed_ms,
                reason="Z3 found the encoded complement satisfiable; this is not accepted as a mathematical witness.",
                certificate={
                    "method": "smt_candidate_complement",
                    "solver": "z3",
                    "result": "sat",
                    "complement_empty": False,
                    "model_is_not_promoted_without_independent_validation": True,
                },
            )
        except Exception as exc:  # Fail closed on translation/runtime issues.
            return self._simple(
                ClosureBackendStatus.ERROR,
                started,
                f"{type(exc).__name__}: {exc}",
            )

    def _simple(
        self,
        status: ClosureBackendStatus,
        started: float,
        reason: str,
        *,
        certificate: dict[str, Any] | None = None,
    ) -> ClosureBackendDiagnostic:
        return ClosureBackendDiagnostic(
            backend=self.name,
            status=status,
            exact=False,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            reason=reason,
            certificate=certificate or {},
        )


class ClosureBackendOrchestrator:
    """Delegate exact complement closure to mature algebra/SMT engines.

    This component intentionally does not implement a custom fixed-point inference language.
    Functional-equation and higher-order quantifier reasoning remain in the PBAE IR/miner layer;
    finite polynomial closure is delegated to Groebner/SMT backends.
    """

    def __init__(
        self,
        *,
        ir_builder: AlgebraicConstraintIRBuilder | None = None,
        groebner_enabled: bool = True,
        smt_enabled: bool = True,
        solver_timeout_seconds: float = 3.0,
    ) -> None:
        self.ir_builder = ir_builder or AlgebraicConstraintIRBuilder()
        self.solver_timeout_seconds = solver_timeout_seconds
        self.groebner = GroebnerComplementBackend(
            enabled=groebner_enabled,
            timeout_seconds=solver_timeout_seconds,
        )
        self.smt = Z3SMTComplementBackend(
            enabled=smt_enabled,
            timeout_seconds=solver_timeout_seconds,
        )

    def run(
        self,
        problem: ProblemSpec,
        typed_candidate: TypedCandidate,
        invariants: list[AbsenceInvariant],
        *,
        budget_seconds: float | None = None,
    ) -> list[ClosureBackendDiagnostic]:
        ir, build_reason = self.ir_builder.build(problem, typed_candidate, invariants)
        diagnostics: list[ClosureBackendDiagnostic] = []
        shared_budget = self.solver_timeout_seconds
        if budget_seconds is not None:
            shared_budget = min(shared_budget, max(0.0, budget_seconds))
        deadline = time.perf_counter() + shared_budget

        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return [
                ClosureBackendDiagnostic(
                    backend="closure_backend_budget",
                    status=ClosureBackendStatus.TIMEOUT,
                    exact=False,
                    elapsed_ms=0.0,
                    reason="No exact-closure backend budget remained after invariant mining.",
                    certificate={
                        "shared_solver_budget_seconds": shared_budget,
                        "ir_build_reason": build_reason,
                    },
                )
            ]

        groebner = self.groebner.run(ir, typed_candidate, timeout_seconds=remaining)
        groebner.certificate.setdefault("ir_build_reason", build_reason)
        groebner.certificate.setdefault("shared_solver_budget_seconds", shared_budget)
        diagnostics.append(groebner)
        expected_source_digest = hashlib.sha256(problem.original_text.encode("utf-8")).hexdigest()
        expected_problem_binding_digest = problem_binding_digest(problem)
        expected_candidate_digest = candidate_binding_digest(typed_candidate)
        expected_ir_digest = algebraic_ir_digest(ir) if ir is not None else None
        if _trusted_closed(
            groebner,
            expected_source_digest=expected_source_digest,
            expected_problem_binding_digest=expected_problem_binding_digest,
            expected_candidate_digest=expected_candidate_digest,
            expected_ir_digest=expected_ir_digest,
        ):
            return diagnostics

        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            diagnostics.append(
                ClosureBackendDiagnostic(
                    backend=self.smt.name,
                    status=ClosureBackendStatus.TIMEOUT,
                    exact=False,
                    elapsed_ms=0.0,
                    reason="Shared exact-closure budget was exhausted before SMT could run.",
                    certificate={
                        "shared_solver_budget_seconds": shared_budget,
                        "ir_build_reason": build_reason,
                        "not_invoked": True,
                    },
                )
            )
            return diagnostics

        smt = self.smt.run(
            ir, typed_candidate, invariants, timeout_seconds=remaining
        )
        smt.certificate.setdefault("ir_build_reason", build_reason)
        smt.certificate.setdefault("shared_solver_budget_seconds", shared_budget)
        diagnostics.append(smt)
        return diagnostics

    def exact_closure(
        self,
        diagnostics: Iterable[ClosureBackendDiagnostic],
        *,
        problem: ProblemSpec,
        typed_candidate: TypedCandidate,
        invariants: list[AbsenceInvariant],
        target_obligations: list[str],
    ) -> tuple[dict[str, Any], VerificationLevel, str] | None:
        expected_source_digest = hashlib.sha256(problem.original_text.encode("utf-8")).hexdigest()
        expected_problem_binding_digest = problem_binding_digest(problem)
        expected_candidate_digest = candidate_binding_digest(typed_candidate)
        expected_ir, _ = self.ir_builder.build(problem, typed_candidate, invariants)
        expected_ir_digest = algebraic_ir_digest(expected_ir) if expected_ir is not None else None
        for diagnostic in diagnostics:
            if not _trusted_closed(
                diagnostic,
                expected_source_digest=expected_source_digest,
                expected_problem_binding_digest=expected_problem_binding_digest,
                expected_candidate_digest=expected_candidate_digest,
                expected_ir_digest=expected_ir_digest,
            ):
                continue
            certificate = dict(diagnostic.certificate)
            certificate.update(
                {
                    "backend": diagnostic.backend,
                    "target_obligations": list(target_obligations),
                    "complement_empty": True,
                    "exact": True,
                }
            )
            return (
                certificate,
                diagnostic.verification_level,
                diagnostic.reason,
            )
        return None


def _trusted_closed(
    diagnostic: ClosureBackendDiagnostic,
    *,
    expected_source_digest: str | None = None,
    expected_problem_binding_digest: str | None = None,
    expected_candidate_digest: str | None = None,
    expected_ir_digest: str | None = None,
) -> bool:
    if not (
        diagnostic.status is ClosureBackendStatus.CLOSED
        and diagnostic.exact
        and diagnostic.verification_level >= VerificationLevel.SYMBOLIC
        and diagnostic.certificate.get("complement_empty") is True
    ):
        return False
    if expected_source_digest is not None and (
        diagnostic.certificate.get("source_digest") != expected_source_digest
    ):
        return False
    if expected_problem_binding_digest is not None and (
        diagnostic.certificate.get("problem_binding_digest")
        != expected_problem_binding_digest
    ):
        return False
    if expected_candidate_digest is not None and (
        diagnostic.certificate.get("candidate_binding_digest")
        != expected_candidate_digest
    ):
        return False
    if expected_ir_digest is not None and (
        diagnostic.certificate.get("ir_digest") != expected_ir_digest
    ):
        return False
    if (
        diagnostic.backend == GroebnerComplementBackend.name
        and diagnostic.certificate.get("cross_check_agreement") is not True
    ):
        return False
    return True


def _infer_numeric_domain(problem: ProblemSpec, variable_name: str) -> str:
    return _infer_numeric_domain_spec(problem, variable_name).base


def _infer_numeric_domain_spec(problem: ProblemSpec, variable_name: str) -> NumericDomainSpec:
    """Infer only an explicit base domain and a source-owned sign qualifier.

    A qualifier such as ``positive integers`` is part of the mathematical domain, not prose.
    v0.12.1 collapsed it to plain ``integer``.  That was safe for absence UNSAT but unsound for
    candidate sufficiency because ``-1`` could be certified as a solution of a positive-integer
    problem.  Preserve the qualifier as a first-class constraint instead.
    """

    source = problem.original_text
    escaped = re.escape(variable_name)
    qualifier_group = (
        r"(?:(positive|negative|nonnegative|non-negative|nonpositive|non-positive)\s+)?"
    )
    integer_patterns = (
        rf"\b(?:find|determine|classify)\s+all\s+{qualifier_group}integers?\s+{escaped}\b",
        rf"\b{escaped}\s*(?:∈|\\in|\bin\b)\s*(?:ℤ|\\mathbb\{{Z\}}|Z\b)(?=\s|[.,;)]|$)",
    )
    real_patterns = (
        rf"\b(?:find|determine|classify)\s+all\s+{qualifier_group}(?:reals?|real\s+numbers?)\s+{escaped}\b",
        rf"\b{escaped}\s*(?:∈|\\in|\bin\b)\s*(?:ℝ|\\mathbb\{{R\}}|R\b)(?=\s|[.,;)]|$)",
    )

    matches: list[tuple[str, str | None]] = []
    for pattern in integer_patterns:
        match = re.search(pattern, source, flags=re.IGNORECASE)
        if match is not None:
            qualifier = next((g for g in match.groups() if isinstance(g, str) and g), None)
            matches.append(("integer", _normalize_domain_qualifier(qualifier)))
    for pattern in real_patterns:
        match = re.search(pattern, source, flags=re.IGNORECASE)
        if match is not None:
            qualifier = next((g for g in match.groups() if isinstance(g, str) and g), None)
            matches.append(("real", _normalize_domain_qualifier(qualifier)))

    if not matches:
        return NumericDomainSpec("unknown")
    bases = {base for base, _ in matches}
    if len(bases) != 1:
        return NumericDomainSpec("unknown")
    qualifiers = {qualifier for _, qualifier in matches if qualifier is not None}
    if len(qualifiers) > 1:
        return NumericDomainSpec("unknown")
    return NumericDomainSpec(next(iter(bases)), next(iter(qualifiers), None))


def _normalize_domain_qualifier(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.lower().replace("-", "")
    return {
        "positive": "positive",
        "negative": "negative",
        "nonnegative": "nonnegative",
        "nonpositive": "nonpositive",
    }.get(normalized)


def _domain_qualifier_relation(
    domain_spec: NumericDomainSpec, variable_name: str
) -> PolynomialRelation | None:
    qualifier = domain_spec.qualifier
    if qualifier is None:
        return None
    operator = {
        "positive": "gt",
        "negative": "lt",
        "nonnegative": "ge",
        "nonpositive": "le",
    }[qualifier]
    return PolynomialRelation(
        operator=operator,
        residual=sp.Symbol(variable_name),
        source_text=f"declared_domain:{qualifier}_{domain_spec.base}",
    )


def _source_constraint_coverage(
    source: str,
    *,
    variable_name: str,
    domain_spec: NumericDomainSpec,
    source_fragment: str | None,
    fragment_parsed: bool,
) -> tuple[bool, str]:
    """Certify full source coverage only for a deliberately narrow canonical grammar.

    Necessary-condition IR may be partial and still prove complement UNSAT.  Positive candidate
    verification is different: every source-side restriction must be represented.  We therefore
    require the entire source to match the supported one-variable classification form; trailing
    sentences, extra assumptions, or unsupported wording make coverage unknown rather than guessed.
    """

    if source_fragment is None or not fragment_parsed:
        return False, "source_fragment_not_fully_parsed"
    if not domain_spec.supported:
        return False, "numeric_domain_not_certified"
    escaped = re.escape(variable_name)
    qualifier = (
        r"(?:(?:positive|negative|nonnegative|non-negative|nonpositive|non-positive)\s+)?"
    )
    domain = r"(?:integers?|reals?|real\s+numbers?)"
    connector = r"(?:such\s+that|satisf(?:y|ies|ying))"
    pattern = (
        rf"^\s*(?:find|determine|classify)\s+all\s+{qualifier}{domain}\s+"
        rf"{escaped}\s+{connector}\s+(.+?)\s*[.?]?\s*$"
    )
    match = re.match(pattern, source, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        return False, "source_contains_untranslated_context_or_noncanonical_scope"
    captured = match.group(1).strip().strip("$ ").rstrip(".?").strip()
    normalized_captured = _normalize_relation_text(captured)
    normalized_fragment = _normalize_relation_text(source_fragment)
    if normalized_captured != normalized_fragment:
        return False, "source_fragment_does_not_cover_full_constraint_tail"
    return True, "canonical_source_constraint_fully_translated"


def _extract_source_constraint_fragment(source: str) -> str | None:
    patterns = (
        r"\bsuch\s+that\s+(.+?)(?:[.;]|$)",
        r"\bsatisf(?:y|ies|ying)\s+(.+?)(?:[.;]|$)",
    )
    matches: list[str] = []
    for pattern in patterns:
        found = re.findall(pattern, source, flags=re.IGNORECASE | re.DOTALL)
        matches.extend(item.strip() for item in found if item.strip())
    # Multiple candidate fragments are ambiguous. Do not pick one by position.
    if len(matches) != 1:
        return None
    return matches[0].strip().strip("$ ")


def _normalize_relation_text(text: str) -> str:
    result = text.strip().strip("$ ")
    replacements = {
        "−": "-",
        "–": "-",
        "^": "**",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "\\leq": "<=",
        "\\le": "<=",
        "\\geq": ">=",
        "\\ge": ">=",
        "\\neq": "!=",
        "\\ne": "!=",
        "\\cdot": "*",
        "\\times": "*",
        "\\,": "",
        "\\!": "",
    }
    for old, new in replacements.items():
        result = result.replace(old, new)
    result = result.replace("{", "(").replace("}", ")")
    result = re.sub(r"\s+", " ", result)
    return result.strip()


def _parse_polynomial_ast(
    text: str,
    *,
    variable_name: str,
    max_degree: int,
    max_terms: int,
    max_chars: int,
) -> sp.Expr:
    normalized = _normalize_relation_text(text)
    if len(normalized) > max_chars:
        raise ClosureBackendError("expression_too_long")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ClosureBackendError("invalid_arithmetic_syntax") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > 256:
        raise ClosureBackendError("arithmetic_ast_node_limit_exceeded")

    def depth(node: ast.AST) -> int:
        children = list(ast.iter_child_nodes(node))
        return 1 if not children else 1 + max(depth(child) for child in children)

    if depth(tree) > 64:
        raise ClosureBackendError("arithmetic_ast_depth_limit_exceeded")
    symbol = sp.Symbol(variable_name)

    def literal_exponent(node: ast.AST) -> int:
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, int):
            return int(node.value)
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.UAdd)
            and isinstance(node.operand, ast.Constant)
            and not isinstance(node.operand.value, bool)
            and isinstance(node.operand.value, int)
        ):
            return int(node.operand.value)
        raise ClosureBackendError("exponent_must_be_literal_integer")

    def convert(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return convert(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ClosureBackendError("only_integer_literals_are_allowed")
            if len(str(abs(node.value))) > 100:
                raise ClosureBackendError("integer_literal_too_large")
            return sp.Integer(node.value)
        if isinstance(node, ast.Name):
            if node.id != variable_name:
                raise ClosureBackendError("undeclared_symbol")
            return symbol
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left = convert(node.left)
            if isinstance(node.op, ast.Pow):
                exponent = literal_exponent(node.right)
                if exponent < 0 or exponent > max_degree:
                    raise ClosureBackendError("exponent_out_of_range")
                return left**exponent
            right = convert(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right.free_symbols:
                    raise ClosureBackendError("variable_denominator_not_polynomial")
                if right == 0:
                    raise ClosureBackendError("division_by_zero")
                return left / right
        raise ClosureBackendError("unsupported_arithmetic_ast")

    expression = convert(tree)
    return _validate_polynomial(
        expression,
        symbol,
        max_degree=max_degree,
        max_terms=max_terms,
    )


def _validate_polynomial(
    expression: sp.Expr,
    symbol: sp.Symbol,
    *,
    max_degree: int,
    max_terms: int,
) -> sp.Expr:
    try:
        polynomial = sp.Poly(expression, symbol, domain=sp.QQ)
    except (sp.PolynomialError, TypeError, ValueError) as exc:
        raise ClosureBackendError("not_a_rational_polynomial") from exc
    degree = polynomial.degree()
    if degree == -sp.oo:
        degree = 0
    if int(degree) > max_degree:
        raise ClosureBackendError("polynomial_degree_limit_exceeded")
    if len(polynomial.terms()) > max_terms:
        raise ClosureBackendError("polynomial_term_limit_exceeded")
    for coefficient in polynomial.all_coeffs():
        rational = sp.Rational(coefficient)
        numerator, denominator = rational.as_numer_denom()
        if len(str(abs(int(numerator)))) > 256 or len(str(abs(int(denominator)))) > 256:
            raise ClosureBackendError("polynomial_coefficient_digit_limit_exceeded")
    return polynomial.as_expr()




def _rational_coefficient_payload(polynomial: sp.Poly) -> list[list[int]]:
    result: list[list[int]] = []
    for coefficient in polynomial.all_coeffs():
        rational = sp.Rational(coefficient)
        numerator, denominator = rational.as_numer_denom()
        result.append([int(numerator), int(denominator)])
    return result

def _run_groebner_isolated(
    payload: dict[str, Any],
    *,
    timeout_seconds: float,
) -> tuple[str, dict[str, Any], str]:
    # Use a standalone Python worker instead of multiprocessing.spawn. This remains killable,
    # works from Windows CLI as well as REPL/notebook/stdin entry points, and cannot deadlock on a
    # multiprocessing Queue feeder. No shell is involved.
    worker = Path(__file__).with_name("_groebner_worker.py")
    command = [sys.executable, str(worker)]
    creationflags = 0
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        creationflags = int(subprocess.CREATE_NO_WINDOW)
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    try:
        try:
            stdout, stderr = process.communicate(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                timeout=max(0.01, timeout_seconds),
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return "timeout", {}, "Groebner computation exceeded the hard subprocess timeout."
    except BaseException:
        process.kill()
        process.communicate()
        raise

    if process.returncode != 0:
        return (
            "error",
            {},
            f"Groebner worker exited with code {process.returncode}: {stderr[-2000:]}",
        )
    if stderr.strip():
        # Warnings on stderr are diagnostic only; the JSON result still controls trust. Keep a
        # bounded copy so a noisy child cannot inflate the report indefinitely.
        stderr_tail = stderr[-2000:]
    else:
        stderr_tail = ""
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return "error", {}, "Groebner worker returned invalid JSON."
    if not isinstance(result, dict):
        return "error", {}, "Groebner worker returned an invalid result envelope."
    if result.get("ok") is not True:
        return "error", {}, str(result.get("error") or "unknown Groebner worker error")
    if stderr_tail:
        result["worker_stderr_tail"] = stderr_tail
    return "ok", result, "ok"


def _verified_modular_constraint(
    invariant: AbsenceInvariant,
    *,
    variable_name: str,
    expected_source_digest: str,
    expected_problem_binding_digest: str,
) -> tuple[int, list[int]] | None:
    if not invariant.verified or invariant.verification_level < VerificationLevel.SYMBOLIC:
        return None
    certificate = invariant.certificate
    if certificate.get("method") != "complete_residue_exhaustion":
        return None
    if certificate.get("source_digest") != expected_source_digest:
        return None
    if certificate.get("problem_binding_digest") != expected_problem_binding_digest:
        return None
    if certificate.get("variable") != variable_name:
        return None
    modulus = certificate.get("modulus")
    residues = certificate.get("allowed_residues")
    if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus <= 1:
        return None
    if not isinstance(residues, list) or not all(
        isinstance(value, int) and not isinstance(value, bool) for value in residues
    ):
        return None
    if any(value < 0 or value >= modulus for value in residues):
        return None
    return modulus, sorted(set(residues))


def _sympy_to_z3(expression: sp.Expr, symbols: dict[str, Any], z3: Any) -> Any:
    if expression.is_Integer:
        return z3.IntVal(int(expression))
    if expression.is_Rational:
        numerator, denominator = expression.as_numer_denom()
        return z3.RealVal(f"{int(numerator)}/{int(denominator)}")
    if expression.is_Symbol:
        try:
            return symbols[str(expression)]
        except KeyError as exc:
            raise ClosureBackendError("z3_translation_undeclared_symbol") from exc
    if expression.is_Add:
        values = [_sympy_to_z3(arg, symbols, z3) for arg in expression.args]
        return sum(values[1:], values[0]) if values else z3.IntVal(0)
    if expression.is_Mul:
        values = [_sympy_to_z3(arg, symbols, z3) for arg in expression.args]
        result = values[0] if values else z3.IntVal(1)
        for value in values[1:]:
            result = result * value
        return result
    if expression.is_Pow:
        base, exponent = expression.args
        if exponent.is_Integer is not True:
            raise ClosureBackendError("z3_non_integer_power")
        exponent_int = int(exponent)
        if exponent_int < 0 or exponent_int > 64:
            raise ClosureBackendError("z3_power_out_of_range")
        return _sympy_to_z3(base, symbols, z3) ** exponent_int
    raise ClosureBackendError(f"z3_unsupported_sympy_node:{type(expression).__name__}")


def json_safe_basis(values: Any, *, max_chars: int) -> list[str]:
    if not isinstance(values, list):
        return []
    result: list[str] = []
    used = 0
    for value in values:
        text = str(value)
        if used + len(text) > max_chars:
            result.append("<basis-truncated>")
            break
        result.append(text)
        used += len(text)
    return result
