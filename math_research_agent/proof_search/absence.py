from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from math_research_agent.core.schemas import (
    AbsenceClosureStatus,
    AbsenceInvariant,
    AttackResolution,
    ClosureBackendDiagnostic,
    ConstraintEdgeRecord,
    ConstraintNodeRecord,
    DevilAdvocateArgument,
    DevilAttackVector,
    ExperimentResult,
    ExperimentStatus,
    EqualitySide,
    Hypothesis,
    InvariantMiningDiagnostic,
    InvariantMiningStatus,
    ProblemSpec,
    ProblemTaskKind,
    ProofByAbsenceSummary,
    TypedCandidate,
    TypedCandidateRepresentation,
    VerificationLevel,
)
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.call_context import bind_llm_call_context
from math_research_agent.llm.request_policy import LLMRequestPolicy, bind_llm_request_policy
from math_research_agent.llm.sync import run_sync
from math_research_agent.llm.telemetry import LLMUsageSnapshot, UsageReportingLLMProvider
from math_research_agent.proof_search.closure_backends import (
    ClosureBackendOrchestrator,
    problem_binding_digest,
)
from math_research_agent.proof_search.dag import ProofDAG
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.research.obligation_evidence import trusted_experiment_obligation_levels
from math_research_agent.research.typed_candidate import typed_candidate_from_metadata


_COMPLETENESS_OBLIGATIONS = {
    "candidate_completeness",
    "candidate_necessity",
    "global_lower_bound",
    "global_upper_bound",
}

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
_MAX_SOURCE_EXPRESSION_CHARS = 2_000
_MAX_SOURCE_EXPRESSION_OPERATIONS = 512
_MAX_SOURCE_EXPONENT = 128
_SAFE_PARSE_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Rational": sp.Rational,
    "Float": sp.Float,
    "Symbol": sp.Symbol,
    "Function": sp.Function,
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
}


class AbsenceEngineError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ParsedFunctionalEquation:
    function_name: str
    variables: tuple[sp.Symbol, ...]
    lhs: sp.Expr
    rhs: sp.Expr
    source: str

    @property
    def residual(self) -> sp.Expr:
        # Keep the raw equation compact. Individual operators simplify only after enforcing
        # source-size and operation-count limits.
        return sp.Add(self.lhs, -self.rhs, evaluate=False)


class ConstraintPropagationGraph:
    """Verified implication graph backed by the project's canonical ``ProofDAG``.

    A graph cycle is *not* treated as a completeness proof. Closure requires an exact
    terminal certificate showing that the complement of the candidate is empty, or that
    the required global bound and attainment obligations are both established.
    """

    def __init__(self, problem: ProblemSpec, hypothesis: Hypothesis) -> None:
        root_key = _digest(
            {
                "kind": "proof_by_absence_root",
                "problem": problem.original_text,
                "hypothesis": hypothesis.id,
                "candidate": hypothesis.metadata.get("semantic_candidate_key"),
            }
        )
        self.dag = ProofDAG(
            ProofState(
                key=f"pbae-root:{root_key}",
                description=(
                    "Assume the original problem constraints and search for a contradiction "
                    "outside the admitted candidate."
                ),
                metadata={"hypothesis_id": hypothesis.id},
            )
        )
        self.nodes: dict[str, ConstraintNodeRecord] = {
            "C0": ConstraintNodeRecord(
                id="C0",
                statement="Original problem constraints hold.",
                derivation="root_assumption",
                verified=True,
                verification_level=VerificationLevel.SYMBOLIC,
                local_confidence=1.0,
                certificate={"source_digest": hashlib.sha256(problem.original_text.encode()).hexdigest()},
            )
        }
        self.edges: list[ConstraintEdgeRecord] = []
        self._dag_node_by_constraint: dict[str, str] = {"C0": self.dag.root_id}

    def add_invariant(self, invariant: AbsenceInvariant) -> str:
        node_id = f"C{len(self.nodes)}"
        dependencies = invariant.dependencies or ["C0"]
        unknown_dependencies = [
            dependency for dependency in dependencies if dependency not in self.nodes
        ]
        if unknown_dependencies:
            raise AbsenceEngineError(
                f"Invariant {invariant.id!r} references unknown constraint nodes: "
                f"{unknown_dependencies}"
            )
        record = ConstraintNodeRecord(
            id=node_id,
            statement=invariant.statement,
            derivation=invariant.derivation,
            depends_on=list(dependencies),
            verification_level=invariant.verification_level,
            verified=invariant.verified,
            local_confidence=1.0 if invariant.verified else 0.3,
            certificate=dict(invariant.certificate),
        )
        self.nodes[node_id] = record
        parent_constraint = dependencies[-1]
        parent_dag_id = self._dag_node_by_constraint[parent_constraint]
        action = ActionProposal(
            key=f"derive:{invariant.id}:{node_id}",
            label=invariant.derivation,
            prior=1.0,
            metadata={"constraint_node_id": node_id, "invariant_id": invariant.id},
        )
        transition = TransitionResult(
            state=ProofState(
                key=f"pbae-constraint:{_digest({'node': node_id, 'statement': invariant.statement, 'deps': dependencies})}",
                description=invariant.statement,
                depth=self.dag.nodes[parent_dag_id].state.depth + 1,
                metadata={
                    "constraint_node_id": node_id,
                    "depends_on_constraints": dependencies,
                    "certificate": invariant.certificate,
                },
            ),
            outcome=SearchOutcome.OPEN,
            reward=0.25 if invariant.verified else 0.0,
            verified=invariant.verified,
            reason=invariant.derivation,
            certificate=dict(invariant.certificate),
        )
        edge_id, _ = self.dag.add_transition(
            parent_dag_id,
            action,
            transition,
            normalized_prior=1.0,
        )
        target_dag_id = self.dag.edges[edge_id].target_id
        self._dag_node_by_constraint[node_id] = target_dag_id
        for dependency in dependencies:
            if dependency in self.nodes:
                parent = self.nodes[dependency]
                if node_id not in parent.implies:
                    parent.implies.append(node_id)
                self.edges.append(
                    ConstraintEdgeRecord(
                        source_id=dependency,
                        target_id=node_id,
                        implication=invariant.derivation,
                        verified=invariant.verified,
                        certificate={"proof_dag_edge_id": edge_id},
                    )
                )
        return node_id

    def add_attack(
        self,
        attack: DevilAdvocateArgument,
        resolution: AttackResolution,
    ) -> tuple[str, str]:
        """Mirror an active attack and its resolution into the constraint graph/ProofDAG.

        The attack node is an obligation, not a derived fact. Only a tool-verified resolution is
        marked verified; neither node can close the proof on its own.
        """

        attack_node_id = f"C{len(self.nodes)}"
        self.nodes[attack_node_id] = ConstraintNodeRecord(
            id=attack_node_id,
            statement=f"Adversarial obligation: {attack.refutation_obligation}",
            derivation="devil_advocate_attack",
            depends_on=["C0"],
            verified=False,
            verification_level=VerificationLevel.UNCHECKED,
            local_confidence=0.3,
            certificate={
                "attack": attack.model_dump(mode="json"),
                "logical_role": "challenge_not_derived_fact",
            },
        )
        attack_transition = TransitionResult(
            state=ProofState(
                key=f"pbae-attack:{_digest(attack.model_dump(mode='json'))}",
                description=attack.attack_hypothesis,
                depth=1,
                metadata={
                    "constraint_node_id": attack_node_id,
                    "logical_role": "adversarial_obligation",
                },
            ),
            outcome=SearchOutcome.OPEN,
            reward=0.0,
            verified=False,
            reason=attack.refutation_obligation,
            certificate={"attack_id": attack.id},
        )
        edge_id, _ = self.dag.add_transition(
            self.dag.root_id,
            ActionProposal(
                key=f"attack:{attack.id}",
                label=attack.attack_hypothesis,
                prior=0.25,
            ),
            attack_transition,
            normalized_prior=0.25,
        )
        attack_dag_id = self.dag.edges[edge_id].target_id
        self._dag_node_by_constraint[attack_node_id] = attack_dag_id
        self.nodes["C0"].implies.append(attack_node_id)
        self.edges.append(
            ConstraintEdgeRecord(
                source_id="C0",
                target_id=attack_node_id,
                implication="opens_adversarial_obligation",
                verified=False,
                certificate={"proof_dag_edge_id": edge_id, "attack_id": attack.id},
            )
        )

        resolution_node_id = f"C{len(self.nodes)}"
        self.nodes[resolution_node_id] = ConstraintNodeRecord(
            id=resolution_node_id,
            statement=f"Attack resolution: {resolution.reason}",
            derivation="adversarial_resolution",
            depends_on=[attack_node_id],
            verified=resolution.verified,
            verification_level=resolution.verification_level,
            local_confidence=1.0 if resolution.verified else 0.3,
            certificate={
                "resolution": resolution.model_dump(mode="json"),
                "does_not_create_completeness": True,
            },
        )
        resolution_transition = TransitionResult(
            state=ProofState(
                key=f"pbae-attack-resolution:{_digest(resolution.model_dump(mode='json'))}",
                description=resolution.reason,
                depth=self.dag.nodes[attack_dag_id].state.depth + 1,
                metadata={
                    "constraint_node_id": resolution_node_id,
                    "attack_id": attack.id,
                },
            ),
            outcome=SearchOutcome.OPEN,
            reward=0.25 if resolution.verified else 0.0,
            verified=resolution.verified,
            reason=resolution.reason,
            certificate=dict(resolution.certificate),
        )
        resolution_edge_id, _ = self.dag.add_transition(
            attack_dag_id,
            ActionProposal(
                key=f"resolve:{attack.id}",
                label=resolution.reason,
                prior=0.5,
            ),
            resolution_transition,
            normalized_prior=0.5,
        )
        self._dag_node_by_constraint[resolution_node_id] = self.dag.edges[
            resolution_edge_id
        ].target_id
        self.nodes[attack_node_id].implies.append(resolution_node_id)
        self.edges.append(
            ConstraintEdgeRecord(
                source_id=attack_node_id,
                target_id=resolution_node_id,
                implication="adversarial_resolution",
                verified=resolution.verified,
                certificate={
                    "proof_dag_edge_id": resolution_edge_id,
                    **resolution.certificate,
                },
            )
        )
        return attack_node_id, resolution_node_id

    def close(
        self,
        *,
        certificate: dict[str, Any],
        level: VerificationLevel,
        reason: str,
        dependencies: list[str],
    ) -> None:
        if level < VerificationLevel.SYMBOLIC:
            raise ValueError("Exact absence closure must be symbolic or formal.")
        if certificate.get("complement_empty") is not True:
            raise ValueError("Exact absence closure requires an explicit complement-empty certificate.")
        dependencies = list(dict.fromkeys(dependencies))
        if not dependencies:
            raise ValueError("Exact absence closure requires at least one verified dependency.")
        missing = [dependency for dependency in dependencies if dependency not in self.nodes]
        if missing:
            raise ValueError(f"Unknown exact-closure dependencies: {missing}")
        unverified = [dependency for dependency in dependencies if not self.nodes[dependency].verified]
        if unverified:
            raise ValueError(f"Exact closure cannot depend on unverified nodes: {unverified}")
        node_id = f"C{len(self.nodes)}"
        self.nodes[node_id] = ConstraintNodeRecord(
            id=node_id,
            statement="The complement of the candidate is empty.",
            derivation="exact_constraint_closure",
            depends_on=dependencies,
            verification_level=level,
            verified=True,
            local_confidence=1.0,
            certificate=dict(certificate),
        )
        parent_constraint = dependencies[-1]
        parent_dag_id = self._dag_node_by_constraint[parent_constraint]
        transition = TransitionResult(
            state=ProofState(
                key=f"pbae-closed:{_digest(certificate)}",
                description="All admissible solutions belong to the candidate set.",
                depth=self.dag.nodes[parent_dag_id].state.depth + 1,
                metadata={
                    "certificate": certificate,
                    "depends_on_constraints": dependencies,
                    "conjunctive_dependency": True,
                },
            ),
            outcome=SearchOutcome.PROVED,
            reward=1.0,
            verified=True,
            reason=reason,
            certificate=dict(certificate),
        )
        edge_id, _ = self.dag.add_transition(
            parent_dag_id,
            ActionProposal(
                key=f"close-complement:{node_id}",
                label="Close the candidate complement by exact implication",
                prior=1.0,
            ),
            transition,
            normalized_prior=1.0,
        )
        self._dag_node_by_constraint[node_id] = self.dag.edges[edge_id].target_id
        for dependency in dependencies:
            if node_id not in self.nodes[dependency].implies:
                self.nodes[dependency].implies.append(node_id)
            self.edges.append(
                ConstraintEdgeRecord(
                    source_id=dependency,
                    target_id=node_id,
                    implication="exact_constraint_closure",
                    verified=True,
                    certificate={
                        "proof_dag_edge_id": edge_id if dependency == parent_constraint else None,
                        "conjunctive_dependency": True,
                        **certificate,
                    },
                )
            )


class InvariantMiner:
    """CPU-only deterministic invariant discovery.

    The miner applies general transformations to a conservative problem IR. It never calls an
    LLM and never upgrades completeness merely because an invariant looks persuasive.
    """

    def __init__(self, *, max_modulus: int = 64, max_substitutions: int = 24) -> None:
        self.max_modulus = max_modulus
        self.max_substitutions = max_substitutions

    def mine(
        self,
        problem: ProblemSpec,
        hypothesis: Hypothesis,
        typed_candidate: TypedCandidate,
    ) -> list[AbsenceInvariant]:
        invariants, _ = self.mine_with_diagnostics(problem, hypothesis, typed_candidate)
        return invariants

    def mine_with_diagnostics(
        self,
        problem: ProblemSpec,
        hypothesis: Hypothesis,
        typed_candidate: TypedCandidate,
    ) -> tuple[list[AbsenceInvariant], list[InvariantMiningDiagnostic]]:
        """Run independent generic operators and isolate failures.

        One unsupported parser shape or one SymPy failure must not erase invariants produced by
        other operators. Diagnostics make silent non-applicability distinguishable from a bug.
        """

        diagnostics: list[InvariantMiningDiagnostic] = []
        parse_started = time.perf_counter()
        try:
            functional = _parse_functional_equation(problem)
        except Exception as exc:
            functional = None
            diagnostics.append(
                InvariantMiningDiagnostic(
                    operator="functional_equation_ir",
                    status=InvariantMiningStatus.ERROR,
                    produced_count=0,
                    reason=f"{type(exc).__name__}: {exc}",
                    elapsed_ms=round((time.perf_counter() - parse_started) * 1000, 3),
                )
            )
        else:
            diagnostics.append(
                InvariantMiningDiagnostic(
                    operator="functional_equation_ir",
                    status=(
                        InvariantMiningStatus.APPLIED
                        if functional is not None
                        else InvariantMiningStatus.SKIPPED
                    ),
                    produced_count=1 if functional is not None else 0,
                    reason=(
                        "A conservative functional-equation IR was parsed."
                        if functional is not None
                        else "The problem is not a supported functional-equation shape."
                    ),
                    elapsed_ms=round((time.perf_counter() - parse_started) * 1000, 3),
                )
            )
        operators: list[tuple[str, Callable[[], list[AbsenceInvariant]]]] = [
            (
                "candidate_complement",
                lambda: [
                    self._candidate_complement_invariant(
                        problem, hypothesis, typed_candidate
                    )
                ],
            ),
            ("integrality_modular", lambda: self._integrality_modular_invariants(problem)),
            (
                "exact_univariate_algebra",
                lambda: self._algebraic_solution_invariants(problem, typed_candidate),
            ),
            (
                "symmetric_substitution",
                lambda: (
                    self._functional_substitution_invariants(functional)
                    if functional is not None
                    else []
                ),
            ),
            (
                "candidate_degree_analysis",
                lambda: (
                    self._candidate_degree_invariants(functional, typed_candidate)
                    if functional is not None
                    else []
                ),
            ),
            ("finite_bijection_invariants", lambda: self._permutation_invariants(problem)),
        ]
        invariants: list[AbsenceInvariant] = []
        for name, operator in operators:
            started = time.perf_counter()
            try:
                produced = operator()
            except Exception as exc:
                diagnostics.append(
                    InvariantMiningDiagnostic(
                        operator=name,
                        status=InvariantMiningStatus.ERROR,
                        produced_count=0,
                        reason=f"{type(exc).__name__}: {exc}",
                        elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
                    )
                )
                continue
            invariants.extend(produced)
            diagnostics.append(
                InvariantMiningDiagnostic(
                    operator=name,
                    status=(
                        InvariantMiningStatus.APPLIED
                        if produced
                        else InvariantMiningStatus.SKIPPED
                    ),
                    produced_count=len(produced),
                    reason=(
                        "Verified invariant(s) produced."
                        if produced
                        else "Operator was not applicable or found no sound invariant."
                    ),
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
                )
            )
        return _deduplicate_invariants(invariants), diagnostics

    @staticmethod
    def _candidate_complement_invariant(
        problem: ProblemSpec,
        hypothesis: Hypothesis,
        typed_candidate: TypedCandidate,
    ) -> AbsenceInvariant:
        return AbsenceInvariant(
            id="I-candidate-complement",
            kind="candidate_complement",
            statement=(
                "Any counterexample to completeness must satisfy the original constraints "
                "while lying outside the canonical typed candidate."
            ),
            derivation="definition_of_candidate_completeness",
            verified=True,
            verification_level=VerificationLevel.SYMBOLIC,
            certificate={
                "task_kind": problem.task_kind.value,
                "candidate_payload": typed_candidate.canonical_payload,
                "hypothesis_id": hypothesis.id,
                "logical_role": "search_target_only",
                "does_not_prove_absence": True,
            },
        )

    def _integrality_modular_invariants(self, problem: ProblemSpec) -> list[AbsenceInvariant]:
        source = problem.original_text

        # Only a fraction that forms an entire side of the asserted equality is eligible, and the
        # *opposite side of that same equality* must be certified integer-valued. A floor or integer
        # word elsewhere in the problem cannot justify divisibility here.
        target_fractions = _extract_target_latex_fractions(source)
        results: list[AbsenceInvariant] = []
        seen_signatures: set[str] = set()
        for index, (numerator_text, denominator_text, opposite_side) in enumerate(
            target_fractions
        ):
            opposite_lower = opposite_side.lower()
            integer_valued = any(
                token in opposite_lower
                for token in ("floor", "\\lfloor", "integer quotient")
            ) or problem.semantic_conventions.target_equality_integer_side in {
                EqualitySide.LEFT,
                EqualitySide.BOTH,
            }
            if not integer_valued:
                continue
            try:
                denominator = int(_normalize_latex_scalar(denominator_text))
            except ValueError:
                continue
            if denominator <= 1 or denominator > self.max_modulus:
                continue
            try:
                numerator = _parse_polynomial(numerator_text)
            except (ValueError, TypeError, sp.SympifyError):
                continue
            symbols = sorted(numerator.free_symbols, key=lambda item: item.name)
            if len(symbols) != 1:
                continue
            symbol = symbols[0]
            allowed: list[int] = []
            residue_evaluation_complete = True
            for residue in range(denominator):
                value = sp.simplify(numerator.subs(symbol, residue))
                if value.is_Integer is not True:
                    residue_evaluation_complete = False
                    break
                if int(value) % denominator == 0:
                    allowed.append(residue)
            if not residue_evaluation_complete or len(allowed) == denominator:
                continue
            alpha_symbol = sp.Symbol("v0", integer=True)
            signature = _digest(
                {
                    "expression": sp.sstr(numerator.xreplace({symbol: alpha_symbol})),
                    "modulus": denominator,
                    "allowed": allowed,
                }
            )
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            results.append(
                AbsenceInvariant(
                    id=f"I-integrality-mod-{index}",
                    kind="modular_constraint",
                    statement=(
                        (
                            f"Because the opposite side is integer-valued, "
                            f"{sp.sstr(numerator)} must be divisible by {denominator}; "
                            f"hence {symbol} mod {denominator} lies in {allowed}."
                        )
                        if allowed
                        else (
                            f"No residue of {symbol} modulo {denominator} makes "
                            f"{sp.sstr(numerator)} divisible by {denominator}."
                        )
                    ),
                    derivation="integrality_then_complete_residue_exhaustion",
                    verified=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                    certificate={
                        "method": "complete_residue_exhaustion",
                        "expression": sp.sstr(numerator),
                        "variable": symbol.name,
                        "modulus": denominator,
                        "allowed_residues": allowed,
                        "domain_exhaustive_modulo": denominator,
                        "domain_exhaustive": (
                            not allowed
                            and _declared_search_domain(source, symbol.name)
                            is sp.S.Integers
                        ),
                        "exact_solution_set": (
                            []
                            if not allowed
                            and _declared_search_domain(source, symbol.name)
                            is sp.S.Integers
                            else None
                        ),
                        "fraction_is_entire_equality_side": True,
                        "source_digest": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                        "problem_binding_digest": problem_binding_digest(problem),
                        "opposite_equality_side_digest": hashlib.sha256(
                            opposite_side.encode("utf-8")
                        ).hexdigest(),
                        "integer_valued_source_certified_by": (
                            "semantic_convention:target_equality_integer_side"
                            if problem.semantic_conventions.target_equality_integer_side
                            in {EqualitySide.LEFT, EqualitySide.BOTH}
                            else "explicit_floor_or_integer_quotient_on_opposite_side"
                        ),
                    },
                )
            )
        return results

    def _algebraic_solution_invariants(
        self,
        problem: ProblemSpec,
        typed_candidate: TypedCandidate,
    ) -> list[AbsenceInvariant]:
        """Solve a conservative one-variable algebraic relation exactly.

        This is a task-generic operator for finite algebraic classifications. It is deliberately
        disabled for sums, floors, unknown functions, inequalities, and multi-variable sources.
        """

        if problem.task_kind not in {ProblemTaskKind.FIND_ALL, ProblemTaskKind.CLASSIFY}:
            return []
        if typed_candidate.representation is not TypedCandidateRepresentation.INTEGER_SET:
            return []
        contract = problem.research_contract
        if contract is None or len(contract.search_variables) != 1:
            return []
        variable_name = contract.search_variables[0]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", variable_name):
            return []
        source = problem.original_text
        lowered = source.lower()
        forbidden = ("floor", "\\lfloor", "sum", "\\sum", "function", "bijection", "permutation")
        if any(token in lowered for token in forbidden):
            return []
        relation_match = re.search(
            r"(?:such\s+that|satisf(?:y|ies))\s+(.+?)(?:[.;]|$)",
            source,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if relation_match is None:
            return []
        relation = relation_match.group(1).strip().strip("$ ")
        if relation.count("=") != 1 or any(token in relation for token in ("<", ">", "≤", "≥")):
            return []
        lhs_text, rhs_text = relation.split("=", 1)
        symbol = sp.Symbol(variable_name, integer=True)
        local_dict = {variable_name: symbol}
        try:
            lhs = _safe_parse_expression(
                _normalize_latex_expression(lhs_text),
                local_dict=local_dict,
            )
            rhs = _safe_parse_expression(
                _normalize_latex_expression(rhs_text),
                local_dict=local_dict,
            )
        except (SyntaxError, TypeError, ValueError, sp.SympifyError):
            return []
        try:
            polynomial = sp.Poly(lhs - rhs, symbol)
        except sp.PolynomialError:
            return []
        if polynomial.degree() > 12 or len(polynomial.terms()) > 128:
            return []
        residual = polynomial.as_expr()
        domain = _declared_search_domain(source, variable_name)
        try:
            solution_set = sp.solveset(sp.Eq(lhs, rhs), symbol, domain=domain)
        except (NotImplementedError, ValueError):
            return []
        if not isinstance(solution_set, sp.FiniteSet):
            return []
        exact_values: list[int] = []
        for value in solution_set:
            if value.is_Integer is not True:
                # The current typed integer-set candidate cannot represent non-integer roots.
                return []
            exact_values.append(int(value))
        exact_values.sort()
        return [
            AbsenceInvariant(
                id="I-exact-algebraic-solution-set",
                kind="exact_constraint_solution",
                statement=(
                    f"Exact symbolic solving over {domain} gives {variable_name} in {exact_values}."
                ),
                derivation="solve_conservative_univariate_polynomial_relation",
                verified=True,
                verification_level=VerificationLevel.SYMBOLIC,
                certificate={
                    "method": "sympy_solveset_exact",
                    "equation": f"{sp.sstr(lhs)} = {sp.sstr(rhs)}",
                    "residual": sp.sstr(residual),
                    "variable": variable_name,
                    "domain": str(domain),
                    "exact_solution_set": exact_values,
                    "domain_exhaustive": True,
                    "source_relation": relation,
                    "source_digest": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                    "problem_binding_digest": problem_binding_digest(problem),
                },
            )
        ]

    def _functional_substitution_invariants(
        self,
        equation: ParsedFunctionalEquation,
    ) -> list[AbsenceInvariant]:
        variables = list(equation.variables)
        if not variables:
            return []
        t = sp.Symbol("t", real=True)
        substitutions: list[tuple[str, dict[sp.Symbol, sp.Expr]]] = [
            ("all_zero", {variable: sp.Integer(0) for variable in variables}),
            ("all_equal", {variable: t for variable in variables}),
        ]
        for variable in variables:
            substitutions.append((f"{variable.name}_zero", {variable: sp.Integer(0)}))
        for left, right in combinations(variables, 2):
            substitutions.append((f"{left.name}_equals_{right.name}", {left: right}))
        invariants: list[AbsenceInvariant] = []
        for index, (label, substitution) in enumerate(substitutions[: self.max_substitutions]):
            residual = sp.simplify(equation.residual.subs(substitution))
            if residual == 0:
                continue
            invariants.append(
                AbsenceInvariant(
                    id=f"I-substitution-{index}",
                    kind="symmetric_substitution",
                    statement=f"Every solution must satisfy {sp.sstr(residual)} = 0.",
                    derivation=f"substitute_{label}_into_original_equation",
                    verified=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                    certificate={
                        "method": "exact_symbolic_substitution",
                        "substitution": {
                            symbol.name: sp.sstr(value) for symbol, value in substitution.items()
                        },
                        "residual": sp.sstr(residual),
                        "function_name": equation.function_name,
                        "source_equation": equation.source,
                        "regularity_assumptions_used": [],
                    },
                )
            )
        # Difference elimination is performed only between exact derived residuals.
        for index, (left, right) in enumerate(combinations(invariants[:6], 2)):
            try:
                left_residual = sp.sympify(left.certificate["residual"])
                right_residual = sp.sympify(right.certificate["residual"])
            except (KeyError, TypeError, sp.SympifyError):
                continue
            difference = sp.simplify(left_residual - right_residual)
            if difference == 0:
                continue
            invariants.append(
                AbsenceInvariant(
                    id=f"I-difference-{index}",
                    kind="difference_elimination",
                    statement=f"Subtracting two necessary relations gives {sp.sstr(difference)} = 0.",
                    derivation="subtract_verified_substitution_relations",
                    dependencies=[left.id, right.id],
                    verified=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                    certificate={
                        "method": "exact_difference_elimination",
                        "left_invariant": left.id,
                        "right_invariant": right.id,
                        "residual": sp.sstr(difference),
                        "regularity_assumptions_used": [],
                    },
                )
            )
        return invariants

    @staticmethod
    def _candidate_degree_invariants(
        equation: ParsedFunctionalEquation,
        typed_candidate: TypedCandidate,
    ) -> list[AbsenceInvariant]:
        if typed_candidate.representation is not TypedCandidateRepresentation.FUNCTION_FAMILY_SET:
            return []
        function = sp.Function(equation.function_name)
        invariants: list[AbsenceInvariant] = []
        for index, family in enumerate(typed_candidate.families):
            variable = sp.Symbol(family.variable, real=True)
            parameters = {name: sp.Symbol(name, real=True) for name in family.parameters}
            try:
                expression = sp.sympify(
                    family.expression,
                    locals={family.variable: variable, **parameters},
                )
            except sp.SympifyError:
                continue

            def replace_call(node: sp.Expr) -> sp.Expr:
                if node.func == function and len(node.args) == 1:
                    return expression.subs(variable, node.args[0])
                return node

            substituted = equation.residual.replace(
                lambda node: getattr(node, "func", None) == function and len(node.args) == 1,
                replace_call,
            )
            residual = sp.simplify(sp.expand(substituted))
            polynomial_symbols = sorted(
                residual.free_symbols - set(parameters.values()), key=lambda item: item.name
            )
            degree = None
            if residual != 0 and polynomial_symbols:
                try:
                    degree = sp.Poly(residual, *polynomial_symbols).total_degree()
                except sp.PolynomialError:
                    degree = None
            invariants.append(
                AbsenceInvariant(
                    id=f"I-candidate-degree-{index}",
                    kind="degree_analysis",
                    statement=(
                        f"For candidate family {family.canonical_expression}, the exact residual is "
                        f"{sp.sstr(residual)}."
                    ),
                    derivation="substitute_typed_family_and_compare_symbolic_degree",
                    verified=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                    certificate={
                        "method": "candidate_degree_analysis",
                        "family": family.canonical_expression,
                        "residual": sp.sstr(residual),
                        "total_degree": degree,
                        "candidate_satisfaction_only": True,
                        "does_not_prove_completeness": True,
                    },
                )
            )
        return invariants

    @staticmethod
    def _permutation_invariants(problem: ProblemSpec) -> list[AbsenceInvariant]:
        source = problem.original_text.lower()
        if not ("bijection" in source or "permutation" in source or "биекц" in source):
            return []
        if not ("floor" in source or "\\lfloor" in source):
            return []
        return [
            AbsenceInvariant(
                id="I-bijection-product",
                kind="structural_invariant",
                statement=(
                    "For a bijection π of {1,…,a}, the product of ratios π(i)/i over all i is 1."
                ),
                derivation="cancel_equal_domain_and_image_products",
                verified=True,
                verification_level=VerificationLevel.SYMBOLIC,
                certificate={
                    "method": "finite_bijection_product_cancellation",
                    "identity": "Product_i(pi(i)/i)=1",
                    "scope": "all_finite_bijections",
                },
            ),
            AbsenceInvariant(
                id="I-floor-layer-cake",
                kind="structural_invariant",
                statement=(
                    "For every nonnegative ratio r, floor(r) equals the number of positive integers "
                    "k with k≤r; summing costs may therefore be converted to threshold counts."
                ),
                derivation="finite_layer_cake_identity_for_floor",
                verified=True,
                verification_level=VerificationLevel.SYMBOLIC,
                certificate={
                    "method": "integer_layer_cake_identity",
                    "identity": "floor(r)=sum_{k>=1} 1[k<=r] for r>=0",
                    "scope": "nonnegative_real_ratios",
                },
            ),
        ]


class AdversarialSelfDebate:
    """Active devil's-advocate checks whose outcomes are proof obligations, not votes."""

    def __init__(
        self,
        *,
        attack_count: int = 5,
        llm_provider: LLMProvider | None = None,
        llm_enabled: bool = False,
        llm_reasoning_effort: str = "low",
        llm_max_tokens: int = 768,
        llm_timeout_seconds: float = 120.0,
    ) -> None:
        self.attack_count = max(1, attack_count)
        self.llm_provider = llm_provider
        self.llm_enabled = llm_enabled and llm_provider is not None
        self.llm_reasoning_effort = llm_reasoning_effort
        self.llm_max_tokens = llm_max_tokens
        self.llm_timeout_seconds = llm_timeout_seconds
        self.llm_attempts = 0
        self.llm_provider_invocations = 0
        self.llm_requests = 0
        self.llm_successful_requests = 0
        self.llm_failed_requests = 0
        self.llm_token_exhausted_requests = 0
        self.llm_error: str | None = None

    def generate(
        self,
        problem: ProblemSpec,
        hypothesis: Hypothesis,
        typed_candidate: TypedCandidate,
    ) -> list[DevilAdvocateArgument]:
        heuristics = self._heuristic_attacks(problem, hypothesis, typed_candidate)
        llm_attacks = self._llm_attacks(problem, hypothesis) if self.llm_enabled else []

        # When LLM debate is enabled, reserve real slots for it. The previous append-then-truncate
        # order could pay for an LLM request while discarding every LLM attack behind five
        # heuristics. Core deterministic audits stay present and remaining slots are filled from
        # both sources.
        if llm_attacks:
            core_vectors = {
                DevilAttackVector.QUANTIFIER_SCOPE,
                DevilAttackVector.DOMAIN_ESCAPE,
                DevilAttackVector.HIDDEN_REGULARITY,
            }
            core = [item for item in heuristics if item.attack_vector in core_vectors]
            reserve = min(len(llm_attacks), max(1, self.attack_count // 2))
            candidates = [
                *core[: max(0, self.attack_count - reserve)],
                *llm_attacks[:reserve],
                *heuristics,
                *llm_attacks[reserve:],
            ]
        else:
            candidates = heuristics

        deduplicated: list[DevilAdvocateArgument] = []
        seen: set[str] = set()
        for attack in candidates:
            key = _normalize_text(
                f"{attack.attack_vector.value}:{attack.attack_hypothesis}"
            )
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(attack)
            if len(deduplicated) >= self.attack_count:
                break
        return deduplicated

    def resolve(
        self,
        attack: DevilAdvocateArgument,
        *,
        problem: ProblemSpec,
        hypothesis: Hypothesis,
        typed_candidate: TypedCandidate,
        invariants: list[AbsenceInvariant],
        exact_closure: bool,
    ) -> AttackResolution:
        del hypothesis  # The resolution is certificate-driven, not a vote on prose.
        vector = attack.attack_vector
        if exact_closure:
            return AttackResolution(
                attack_id=attack.id,
                status="refuted",
                verified=True,
                verification_level=VerificationLevel.SYMBOLIC,
                reason="An exact complement-emptiness certificate excludes this attack.",
                certificate={
                    "exact_closure": True,
                    "resolver": "constraint_closure",
                },
            )

        if vector is DevilAttackVector.QUANTIFIER_SCOPE:
            contract = problem.research_contract
            task_kind_match = contract is not None and typed_candidate.task_kind is problem.task_kind
            return AttackResolution(
                attack_id=attack.id,
                status="open",
                verified=False,
                reason=(
                    "Typed admission preserves the task kind, but no domain-exhaustive "
                    "certificate proves that every source quantifier was discharged."
                ),
                certificate={
                    "task_kind_match": task_kind_match,
                    "exact_closure": False,
                    "task_kind_match_is_not_quantifier_proof": True,
                },
            )

        if vector is DevilAttackVector.DOMAIN_ESCAPE:
            total_real_family_admission = (
                typed_candidate.representation
                is TypedCandidateRepresentation.FUNCTION_FAMILY_SET
                and bool(typed_candidate.families)
                and all(
                    family.family_kind not in {"unsupported", "partial"}
                    for family in typed_candidate.families
                )
            )
            if total_real_family_admission:
                return AttackResolution(
                    attack_id=attack.id,
                    status="refuted",
                    verified=True,
                    verification_level=VerificationLevel.SYMBOLIC,
                    reason=(
                        "Typed family admission certified each listed expression as a supported "
                        "total real family. This refutes only the candidate-domain attack, not "
                        "completeness."
                    ),
                    certificate={
                        "typed_total_real_family_admission": True,
                        "does_not_prove_completeness": True,
                    },
                )
            return AttackResolution(
                attack_id=attack.id,
                status="open",
                verified=False,
                reason="No exact totality/codomain certificate resolves this attack.",
                certificate={"typed_total_real_family_admission": False},
            )

        if vector is DevilAttackVector.HIDDEN_REGULARITY:
            recorded = [
                invariant.certificate.get("regularity_assumptions_used")
                for invariant in invariants
                if "regularity_assumptions_used" in invariant.certificate
            ]
            used = sorted(
                {
                    str(assumption)
                    for assumptions in recorded
                    if isinstance(assumptions, list)
                    for assumption in assumptions
                }
            )
            verified_audit = bool(recorded) and not used
            return AttackResolution(
                attack_id=attack.id,
                status="refuted" if verified_audit else "open",
                verified=verified_audit,
                verification_level=(
                    VerificationLevel.SYMBOLIC
                    if verified_audit
                    else VerificationLevel.UNCHECKED
                ),
                reason=(
                    "All applicable substitution/difference certificates explicitly record no "
                    "regularity assumptions."
                    if verified_audit
                    else "No complete regularity-assumption audit is available."
                ),
                certificate={
                    "regularity_records_present": bool(recorded),
                    "regularity_assumptions_used": used,
                    "does_not_prove_completeness": True,
                },
            )

        if vector in {
            DevilAttackVector.ALTERNATIVE_STRUCTURE,
            DevilAttackVector.BOUNDARY_OR_DEGENERATE,
            DevilAttackVector.BETTER_EXTREMIZER,
        }:
            return AttackResolution(
                attack_id=attack.id,
                status="open",
                verified=False,
                reason=(
                    "No exhaustive partition or exact complement-emptiness certificate excludes "
                    "this attack."
                ),
                certificate={"exact_closure": False},
            )
        return AttackResolution(
            attack_id=attack.id,
            status="unsupported",
            verified=False,
            reason="No deterministic resolver is available for this attack vector.",
        )

    def _heuristic_attacks(
        self,
        problem: ProblemSpec,
        hypothesis: Hypothesis,
        typed_candidate: TypedCandidate,
    ) -> list[DevilAdvocateArgument]:
        target = hypothesis.claim
        if problem.task_kind is ProblemTaskKind.FUNCTIONAL_EQUATION:
            alternative = "A discontinuous, piecewise, or non-measurable solution lies outside the listed families."
            boundary = "A parameter value degenerates a listed family or creates an omitted constant/affine case."
        elif problem.task_kind in {ProblemTaskKind.OPTIMIZE_MIN, ProblemTaskKind.OPTIMIZE_MAX}:
            alternative = "A structurally different extremizer beats the proposed value."
            boundary = "A smallest parameter or transition point violates the formula."
        else:
            alternative = "A solution exists outside the listed set or congruence classes."
            boundary = "A boundary, zero, negative, or exceptional divisibility case was omitted."
        vectors = [
            (
                DevilAttackVector.QUANTIFIER_SCOPE,
                "The proof may establish the claim only on a sampled or narrower domain.",
                "Show that every quantified variable and domain in the source is preserved.",
            ),
            (
                DevilAttackVector.DOMAIN_ESCAPE,
                "A candidate may be undefined or leave the source codomain on some input.",
                "Certify totality and codomain compatibility for every admitted family/value.",
            ),
            (
                DevilAttackVector.BOUNDARY_OR_DEGENERATE,
                boundary,
                "Split and discharge all parameter-degenerate and boundary cases.",
            ),
            (
                DevilAttackVector.ALTERNATIVE_STRUCTURE,
                alternative,
                "Derive an exhaustive structural classification or an empty complement.",
            ),
            (
                DevilAttackVector.HIDDEN_REGULARITY,
                "The argument may silently assume continuity, differentiability, measurability, or monotonicity.",
                "Audit every implication and remove or prove all regularity assumptions.",
            ),
        ]
        return [
            DevilAdvocateArgument(
                id=f"DA-{index + 1}",
                target_claim=target,
                attack_vector=vector,
                attack_hypothesis=attack,
                refutation_obligation=obligation,
                source="heuristic",
                exhaustive_partition=False,
            )
            for index, (vector, attack, obligation) in enumerate(vectors)
        ]

    def _llm_attacks(
        self,
        problem: ProblemSpec,
        hypothesis: Hypothesis,
    ) -> list[DevilAdvocateArgument]:
        # Imported lazily to keep the deterministic engine independent of provider schemas.
        from math_research_agent.llm.schemas import ConciseDevilAdvocateAttackProposal

        allowed_vectors = ", ".join(item.value for item in DevilAttackVector)
        context = {
            "task_kind": problem.task_kind.value,
            "domain": problem.domain.value,
            "target": problem.target_claim[:1_200],
            "constraints": problem.constraints[:8],
            "candidate": hypothesis.claim[:1_200],
            "open_obligations": sorted(
                set(hypothesis.proof_obligations) & _COMPLETENESS_OBLIGATIONS
            ),
        }
        prompt = (
            "Return exactly one concise devil's-advocate attack against completeness. "
            "Do not solve the problem, grade the claim, provide a proof sketch, or claim the "
            "attack succeeds. Keep each text field under 35 words. "
            f"attack_vector must be one of: {allowed_vectors}. Context: "
            + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        )
        self.llm_attempts += 1
        usage_before = _provider_usage_snapshot(self.llm_provider)
        self.llm_provider_invocations += 1
        try:
            with bind_llm_call_context("proof-by-absence-debate"):
                with bind_llm_request_policy(
                    LLMRequestPolicy(
                        label="proof_by_absence_debate",
                        reasoning_effort=self.llm_reasoning_effort,
                        max_tokens=self.llm_max_tokens,
                        timeout_seconds=self.llm_timeout_seconds,
                    )
                ):
                    item = run_sync(
                        self.llm_provider.complete_json(  # type: ignore[union-attr]
                            prompt,
                            ConciseDevilAdvocateAttackProposal,
                        )
                    )
        except Exception as exc:
            request_count = _provider_request_delta(
                self.llm_provider,
                usage_before,
                success=False,
            )
            self.llm_requests += request_count
            self.llm_failed_requests += request_count
            if _is_token_exhaustion_error(exc):
                self.llm_token_exhausted_requests += request_count
            self.llm_error = f"{type(exc).__name__}: {exc}"
            return []

        request_count = _provider_request_delta(
            self.llm_provider,
            usage_before,
            success=True,
        )
        self.llm_requests += request_count
        # One invocation can consume multiple API requests when an ``auto`` response-format
        # attempt is rejected and the provider falls back to prompt-only JSON.  Only the final
        # request produced the validated response; preceding requests are failed requests, not
        # successes hidden inside one successful invocation.
        if request_count:
            self.llm_successful_requests += 1
            self.llm_failed_requests += max(0, request_count - 1)
        return [
            DevilAdvocateArgument(
                id="DA-LLM-1",
                target_claim=hypothesis.claim,
                attack_vector=item.attack_vector,
                attack_hypothesis=item.attack_hypothesis,
                refutation_obligation=item.refutation_obligation,
                source="llm",
                exhaustive_partition=False,
            )
        ]



class ProofByAbsenceEngine:
    """Search for a verified proof that no solutions exist outside a typed candidate."""

    def __init__(
        self,
        *,
        invariant_miner: InvariantMiner | None = None,
        llm_provider: LLMProvider | None = None,
        attack_count: int = 5,
        llm_attacks_enabled: bool = False,
        llm_reasoning_effort: str = "low",
        llm_max_tokens: int = 768,
        llm_timeout_seconds: float = 120.0,
        timeout_seconds: float = 10.0,
        closure_backends_enabled: bool = True,
        groebner_enabled: bool = True,
        smt_enabled: bool = True,
        solver_timeout_seconds: float = 3.0,
    ) -> None:
        self.invariant_miner = invariant_miner or InvariantMiner()
        self.llm_provider = llm_provider
        self.attack_count = attack_count
        self.llm_attacks_enabled = llm_attacks_enabled
        self.llm_reasoning_effort = llm_reasoning_effort
        self.llm_max_tokens = llm_max_tokens
        self.llm_timeout_seconds = llm_timeout_seconds
        self.timeout_seconds = timeout_seconds
        self.closure_backends_enabled = closure_backends_enabled
        # A backend cannot own more time than the enclosing PBAE stage. Solver-specific hard
        # timeouts are a safety boundary, not a request to overrun the research budget.
        bounded_solver_timeout = min(solver_timeout_seconds, timeout_seconds)
        self.closure_backends = ClosureBackendOrchestrator(
            groebner_enabled=closure_backends_enabled and groebner_enabled,
            smt_enabled=closure_backends_enabled and smt_enabled,
            solver_timeout_seconds=bounded_solver_timeout,
        )

    def run(
        self,
        problem: ProblemSpec,
        hypothesis: Hypothesis,
    ) -> tuple[ProofByAbsenceSummary, ExperimentResult]:
        started = time.perf_counter()
        target_obligations = sorted(
            set(hypothesis.proof_obligations) & _COMPLETENESS_OBLIGATIONS
        )
        typed_candidate = typed_candidate_from_metadata(
            hypothesis.metadata,
            candidate_answer=hypothesis.candidate_answer,
            candidate_kind=hypothesis.candidate_kind,
            fallback_claim=hypothesis.claim,
        )
        if not target_obligations:
            summary = ProofByAbsenceSummary(
                enabled=True,
                hypothesis_id=hypothesis.id,
                status=AbsenceClosureStatus.UNSUPPORTED,
                target_obligations=[],
                reason="The candidate has no completeness/necessity/global-bound obligation.",
            )
            return summary, self._experiment(summary)
        if typed_candidate is None:
            summary = ProofByAbsenceSummary(
                enabled=True,
                hypothesis_id=hypothesis.id,
                status=AbsenceClosureStatus.UNSUPPORTED,
                target_obligations=target_obligations,
                reason="No integrity-checked TypedCandidate is available.",
            )
            return summary, self._experiment(summary)

        graph = ConstraintPropagationGraph(problem, hypothesis)
        mining_diagnostics: list[InvariantMiningDiagnostic] = []
        closure_backend_diagnostics: list[ClosureBackendDiagnostic] = []
        debate: AdversarialSelfDebate | None = None
        try:
            invariants, mining_diagnostics = self.invariant_miner.mine_with_diagnostics(
                problem, hypothesis, typed_candidate
            )
            invariant_node_ids: dict[str, str] = {}
            pending_invariants = list(invariants)
            while pending_invariants:
                progressed = False
                for invariant in list(pending_invariants):
                    if any(
                        dependency not in invariant_node_ids
                        for dependency in invariant.dependencies
                    ):
                        continue
                    translated_dependencies = [
                        invariant_node_ids[dependency]
                        for dependency in invariant.dependencies
                    ]
                    graph_invariant = (
                        invariant.model_copy(
                            update={"dependencies": translated_dependencies}, deep=True
                        )
                        if translated_dependencies != invariant.dependencies
                        else invariant
                    )
                    invariant_node_ids[invariant.id] = graph.add_invariant(graph_invariant)
                    pending_invariants.remove(invariant)
                    progressed = True
                    if time.perf_counter() - started > self.timeout_seconds:
                        raise TimeoutError(
                            "ProofByAbsenceEngine timed out while mining invariants."
                        )
                if not progressed:
                    unresolved = {
                        invariant.id: list(invariant.dependencies)
                        for invariant in pending_invariants
                    }
                    raise AbsenceEngineError(
                        "Invariant dependency graph contains a cycle or dangling reference: "
                        f"{unresolved}"
                    )

            # Exact local certificates are cheaper and already independently verified. Industrial
            # solvers are an escalation layer, not a tax on every candidate: invoke them only
            # while the absence obligation is still open. This also keeps hard-isolated SymPy
            # startup costs from multiplying across candidates whose complement is already closed.
            invariant_closure = self._exact_closure_from_invariants(
                problem,
                invariants,
                typed_candidate,
                target_obligations,
            )
            existing_evidence_closure = (
                None
                if invariant_closure is not None
                else self._exact_closure_from_existing_evidence(
                    hypothesis,
                    typed_candidate,
                    target_obligations,
                )
            )
            backend_closure = None
            if (
                self.closure_backends_enabled
                and invariant_closure is None
                and existing_evidence_closure is None
            ):
                remaining_pbae_budget = self.timeout_seconds - (time.perf_counter() - started)
                if remaining_pbae_budget <= 0:
                    raise TimeoutError(
                        "ProofByAbsenceEngine exhausted its budget before exact closure backends."
                    )
                closure_backend_diagnostics = self.closure_backends.run(
                    problem,
                    typed_candidate,
                    invariants,
                    budget_seconds=remaining_pbae_budget,
                )
                if time.perf_counter() - started > self.timeout_seconds:
                    raise TimeoutError(
                        "ProofByAbsenceEngine timed out during exact closure backends."
                    )
                backend_closure = self.closure_backends.exact_closure(
                    closure_backend_diagnostics,
                    problem=problem,
                    typed_candidate=typed_candidate,
                    invariants=invariants,
                    target_obligations=target_obligations,
                )
            closure = invariant_closure or existing_evidence_closure or backend_closure
            exact_closure = closure is not None
            closure_support_nodes: list[str] = []
            if backend_closure is not None:
                backend_name = str(backend_closure[0].get("backend", "closure_backend"))
                backend_invariant = AbsenceInvariant(
                    id=f"I-closure-backend-{_digest(backend_closure[0])[:12]}",
                    kind="exact_complement_closure",
                    statement=(
                        f"{backend_name} proved that no source-compatible solution exists "
                        "outside the canonical typed candidate."
                    ),
                    derivation="industrial_solver_candidate_complement_unsat",
                    verified=True,
                    verification_level=backend_closure[1],
                    certificate=dict(backend_closure[0]),
                )
                invariants.append(backend_invariant)
                support_node = graph.add_invariant(backend_invariant)
                invariant_node_ids[backend_invariant.id] = support_node
                closure_support_nodes.append(support_node)
                # Preserve an independently mined exact certificate as an additional verified
                # dependency when available. The industrial backend is sufficient on its own,
                # but redundant provenance catches backend/IR regressions and keeps prior proof
                # dependencies visible instead of silently replacing them.
                if invariant_closure is not None:
                    invariant_id = str(invariant_closure[0].get("invariant_id", ""))
                    invariant_support = invariant_node_ids.get(invariant_id)
                    if invariant_support is None:
                        raise AbsenceEngineError(
                            "Independent invariant closure lacks a graph support node."
                        )
                    closure_support_nodes.append(invariant_support)
            elif invariant_closure is not None:
                invariant_id = str(invariant_closure[0].get("invariant_id", ""))
                support_node = invariant_node_ids.get(invariant_id)
                if support_node is None:
                    raise AbsenceEngineError(
                        "Exact invariant closure was produced without a graph support node."
                    )
                closure_support_nodes.append(support_node)
            elif existing_evidence_closure is not None:
                evidence_invariant = AbsenceInvariant(
                    id="I-existing-exact-evidence",
                    kind="existing_exact_evidence",
                    statement=(
                        "Existing trusted symbolic/formal evidence closes every required "
                        "absence obligation for this typed candidate."
                    ),
                    derivation="compose_trusted_exact_obligation_certificates",
                    verified=True,
                    verification_level=existing_evidence_closure[1],
                    certificate=dict(existing_evidence_closure[0]),
                )
                invariants.append(evidence_invariant)
                support_node = graph.add_invariant(evidence_invariant)
                invariant_node_ids[evidence_invariant.id] = support_node
                closure_support_nodes.append(support_node)

            debate = AdversarialSelfDebate(
                attack_count=self.attack_count,
                llm_provider=self.llm_provider,
                # Once an exact complement-empty certificate exists, paid adversarial
                # generation cannot strengthen the proof. Deterministic audit vectors remain,
                # while LLM debate is reserved for genuinely open completeness frontiers.
                llm_enabled=self.llm_attacks_enabled and not exact_closure,
                llm_reasoning_effort=self.llm_reasoning_effort,
                llm_max_tokens=self.llm_max_tokens,
                llm_timeout_seconds=self.llm_timeout_seconds,
            )
            attacks = debate.generate(problem, hypothesis, typed_candidate)
            resolutions = [
                debate.resolve(
                    attack,
                    problem=problem,
                    hypothesis=hypothesis,
                    typed_candidate=typed_candidate,
                    invariants=invariants,
                    exact_closure=exact_closure,
                )
                for attack in attacks
            ]
            resolution_nodes: list[str] = []
            for attack, resolution in zip(attacks, resolutions, strict=True):
                _, resolution_node = graph.add_attack(attack, resolution)
                resolution_nodes.append(resolution_node)
            all_attacks_resolved = bool(attacks) and all(
                resolution.status == "refuted" and resolution.verified
                for resolution in resolutions
            )
            # A finite debate is a proof audit, not an exhaustive proof. It can block closure;
            # it cannot create closure unless its attack set is itself an exact partition.
            exhaustive_attack_partition = bool(attacks) and all(
                attack.exhaustive_partition for attack in attacks
            )
            completeness_verified = exact_closure and (
                all_attacks_resolved or not attacks
            )
            level = (
                closure[1]
                if completeness_verified and closure is not None
                else VerificationLevel.UNCHECKED
            )
            if completeness_verified and closure is not None:
                # The terminal ProofDAG node is created only after the exact mathematical
                # certificate and the adversarial audit are both represented in the graph.
                # Open/heuristic attacks can never become proof dependencies.
                graph.close(
                    certificate=closure[0],
                    level=closure[1],
                    reason=closure[2],
                    dependencies=[*closure_support_nodes, *resolution_nodes],
                )
            if completeness_verified:
                status = (
                    AbsenceClosureStatus.CLOSED_FORMAL
                    if level is VerificationLevel.FORMAL
                    else AbsenceClosureStatus.CLOSED_SYMBOLIC
                )
                reason = "Exact complement closure was verified and every generated attack was discharged."
            elif invariants or attacks:
                status = AbsenceClosureStatus.PARTIAL
                open_attacks = sum(resolution.status != "refuted" for resolution in resolutions)
                reason = (
                    f"Found {len(invariants)} invariants and {len(attacks)} attacks; "
                    f"{open_attacks} attacks remain open and no exact complement closure exists."
                )
            else:
                status = AbsenceClosureStatus.UNSUPPORTED
                reason = "No sound invariant or executable adversarial obligation was produced."

            summary = ProofByAbsenceSummary(
                enabled=True,
                hypothesis_id=hypothesis.id,
                status=status,
                target_obligations=target_obligations,
                invariants=invariants,
                mining_diagnostics=mining_diagnostics,
                closure_backend_diagnostics=closure_backend_diagnostics,
                attacks=attacks,
                attack_resolutions=resolutions,
                constraint_nodes=list(graph.nodes.values()),
                constraint_edges=graph.edges,
                proof_dag_node_count=len(graph.dag.nodes),
                proof_dag_edge_count=len(graph.dag.edges),
                exact_closure=exact_closure,
                completeness_verified=completeness_verified,
                verification_level=level,
                confidence_ceiling=(
                    1.0
                    if level is VerificationLevel.FORMAL
                    else (0.75 if completeness_verified else 0.35)
                ),
                llm_attack_enabled=debate.llm_enabled,
                llm_attack_reasoning_effort=(
                    debate.llm_reasoning_effort if debate.llm_enabled else None
                ),
                llm_attack_max_tokens=(debate.llm_max_tokens if debate.llm_enabled else 0),
                llm_attack_timeout_seconds=(
                    debate.llm_timeout_seconds if debate.llm_enabled else 0.0
                ),
                llm_attack_attempts=debate.llm_attempts,
                llm_attack_provider_invocations=debate.llm_provider_invocations,
                llm_attack_requests=debate.llm_requests,
                llm_attack_successful_requests=debate.llm_successful_requests,
                llm_attack_failed_requests=debate.llm_failed_requests,
                llm_attack_token_exhausted_requests=(
                    debate.llm_token_exhausted_requests
                ),
                llm_attack_error=debate.llm_error,
                reason=reason,
                certificate={
                    "engine": "proof_by_absence_v2",
                    "operator_diagnostics": [
                        item.model_dump(mode="json") for item in mining_diagnostics
                    ],
                    "closure_backend_diagnostics": [
                        item.model_dump(mode="json") for item in closure_backend_diagnostics
                    ],
                    "exact_closure_certificate": closure[0] if closure else None,
                    "all_attacks_resolved": all_attacks_resolved,
                    "exhaustive_attack_partition": exhaustive_attack_partition,
                    "finite_debate_is_not_completeness_proof": True,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )
        except TimeoutError as exc:
            summary = self._error_summary(
                hypothesis_id=hypothesis.id,
                target_obligations=target_obligations,
                mining_diagnostics=mining_diagnostics,
                closure_backend_diagnostics=closure_backend_diagnostics,
                graph=graph,
                debate=debate,
                error=exc,
            )
        except Exception as exc:
            summary = self._error_summary(
                hypothesis_id=hypothesis.id,
                target_obligations=target_obligations,
                mining_diagnostics=mining_diagnostics,
                closure_backend_diagnostics=closure_backend_diagnostics,
                graph=graph,
                debate=debate,
                error=exc,
            )
        return summary, self._experiment(summary)

    @staticmethod
    def _error_summary(
        *,
        hypothesis_id: str,
        target_obligations: list[str],
        mining_diagnostics: list[InvariantMiningDiagnostic],
        closure_backend_diagnostics: list[ClosureBackendDiagnostic],
        graph: ConstraintPropagationGraph,
        debate: AdversarialSelfDebate | None,
        error: Exception,
    ) -> ProofByAbsenceSummary:
        return ProofByAbsenceSummary(
            enabled=True,
            hypothesis_id=hypothesis_id,
            status=AbsenceClosureStatus.ERROR,
            target_obligations=target_obligations,
            mining_diagnostics=mining_diagnostics,
            closure_backend_diagnostics=closure_backend_diagnostics,
            constraint_nodes=list(graph.nodes.values()),
            constraint_edges=graph.edges,
            proof_dag_node_count=len(graph.dag.nodes),
            proof_dag_edge_count=len(graph.dag.edges),
            llm_attack_enabled=bool(debate and debate.llm_enabled),
            llm_attack_reasoning_effort=(
                debate.llm_reasoning_effort if debate and debate.llm_enabled else None
            ),
            llm_attack_max_tokens=(
                debate.llm_max_tokens if debate and debate.llm_enabled else 0
            ),
            llm_attack_timeout_seconds=(
                debate.llm_timeout_seconds if debate and debate.llm_enabled else 0.0
            ),
            llm_attack_attempts=debate.llm_attempts if debate else 0,
            llm_attack_provider_invocations=(
                debate.llm_provider_invocations if debate else 0
            ),
            llm_attack_requests=debate.llm_requests if debate else 0,
            llm_attack_successful_requests=(
                debate.llm_successful_requests if debate else 0
            ),
            llm_attack_failed_requests=(debate.llm_failed_requests if debate else 0),
            llm_attack_token_exhausted_requests=(
                debate.llm_token_exhausted_requests if debate else 0
            ),
            llm_attack_error=debate.llm_error if debate else None,
            reason=f"{type(error).__name__}: {error}",
        )

    @staticmethod
    def should_run(problem: ProblemSpec, hypothesis: Hypothesis) -> bool:
        if hypothesis.metadata.get("candidate_executable") is not True:
            return False
        if hypothesis.status.value in {"refuted", "deprecated"}:
            return False
        target = set(hypothesis.proof_obligations) & _COMPLETENESS_OBLIGATIONS
        if not target:
            return False
        if hypothesis.metadata.get("proof_by_absence_attempted") is True:
            return False
        if any(
            experiment.status in {
                ExperimentStatus.COUNTEREXAMPLE_FOUND,
                ExperimentStatus.FORMAL_REJECTED,
            }
            or experiment.output_data.get("candidate_counterexample_validated") is True
            for experiment in hypothesis.experiments
        ):
            return False
        # PBAE proves absence outside the candidate; it must not be the first component that
        # lends positive credibility to the candidate itself.  Require trusted evidence for at
        # least one non-completeness obligation when such an obligation exists.  This prevents a
        # superset candidate from receiving an exact complement certificate before any listed
        # member has been validated against the source.
        if any(
            experiment.status is ExperimentStatus.FORMAL_ACCEPTED
            for experiment in hypothesis.experiments
        ):
            return False
        non_absence = set(hypothesis.proof_obligations) - _COMPLETENESS_OBLIGATIONS
        trusted: dict[str, VerificationLevel] = {}
        for experiment in hypothesis.experiments:
            for obligation, level in trusted_experiment_obligation_levels(
                experiment,
                declared_obligations=hypothesis.proof_obligations,
            ).items():
                trusted[obligation] = max(
                    trusted.get(obligation, VerificationLevel.UNCHECKED), level
                )
        if non_absence:
            return any(
                trusted.get(obligation, VerificationLevel.UNCHECKED)
                > VerificationLevel.UNCHECKED
                for obligation in non_absence
            )
        return bool(trusted)

    @staticmethod
    def _exact_closure_from_invariants(
        problem: ProblemSpec,
        invariants: list[AbsenceInvariant],
        typed_candidate: TypedCandidate,
        target_obligations: list[str],
    ) -> tuple[dict[str, Any], VerificationLevel, str] | None:
        if typed_candidate.representation is not TypedCandidateRepresentation.INTEGER_SET:
            return None
        candidate_values = sorted(set(typed_candidate.integer_values))
        expected_source_digest = hashlib.sha256(problem.original_text.encode("utf-8")).hexdigest()
        expected_problem_binding_digest = problem_binding_digest(problem)
        allowed_methods = {"sympy_solveset_exact", "complete_residue_exhaustion"}
        for invariant in invariants:
            if not invariant.verified or invariant.verification_level < VerificationLevel.SYMBOLIC:
                continue
            certificate = invariant.certificate
            if certificate.get("method") not in allowed_methods:
                continue
            if certificate.get("source_digest") != expected_source_digest:
                continue
            if certificate.get("problem_binding_digest") != expected_problem_binding_digest:
                continue
            if certificate.get("domain_exhaustive") is not True:
                continue
            exact = certificate.get("exact_solution_set")
            if not isinstance(exact, list) or not all(
                isinstance(value, int) and not isinstance(value, bool) for value in exact
            ):
                continue
            if sorted(set(exact)) != candidate_values:
                continue
            return (
                {
                    "method": "exact_invariant_solution_set_matches_candidate",
                    "invariant_id": invariant.id,
                    "candidate_values": candidate_values,
                    "exact_solution_set": sorted(set(exact)),
                    "source_digest": expected_source_digest,
                    "problem_binding_digest": expected_problem_binding_digest,
                    "target_obligations": target_obligations,
                    "complement_empty": True,
                },
                invariant.verification_level,
                "A source-bound, domain-exhaustive exact solution set equals the canonical candidate.",
            )
        return None

    @staticmethod
    def _exact_closure_from_existing_evidence(
        hypothesis: Hypothesis,
        typed_candidate: TypedCandidate,
        target_obligations: list[str],
    ) -> tuple[dict[str, Any], VerificationLevel, str] | None:
        levels: dict[str, VerificationLevel] = {}
        certificates: list[dict[str, Any]] = []
        for experiment in hypothesis.experiments:
            trusted_levels = trusted_experiment_obligation_levels(
                experiment,
                declared_obligations=target_obligations,
            )
            exact_scope = (
                experiment.status is ExperimentStatus.FORMAL_ACCEPTED
                or experiment.output_data.get("universal_proof") is True
                or experiment.output_data.get("complement_empty") is True
            )
            if not exact_scope:
                continue
            for obligation, level in trusted_levels.items():
                if level < VerificationLevel.SYMBOLIC:
                    continue
                levels[obligation] = max(
                    levels.get(obligation, VerificationLevel.UNCHECKED), level
                )
                certificates.append(
                    {
                        "experiment_id": experiment.id,
                        "obligation": obligation,
                        "level": int(level),
                        "output_digest": _digest(experiment.output_data),
                    }
                )
        if not all(obligation in levels for obligation in target_obligations):
            return None
        weakest = min(levels.values())
        certificate = {
            "method": "compose_existing_exact_obligation_certificates",
            "candidate_payload": typed_candidate.canonical_payload,
            "obligation_levels": {key: int(value) for key, value in levels.items()},
            "dependencies": certificates,
            "complement_empty": True,
        }
        return (
            certificate,
            weakest,
            "Existing symbolic/formal evidence already closes every absence obligation.",
        )

    @staticmethod
    def _experiment(summary: ProofByAbsenceSummary) -> ExperimentResult:
        if summary.completeness_verified:
            status = (
                ExperimentStatus.FORMAL_ACCEPTED
                if summary.verification_level is VerificationLevel.FORMAL
                else ExperimentStatus.SYMBOLIC_SUPPORT
            )
            level = summary.verification_level
            verified_obligations = summary.target_obligations
            obligation_levels = {
                obligation: int(summary.verification_level)
                for obligation in summary.target_obligations
            }
        elif summary.status is AbsenceClosureStatus.ERROR:
            status = ExperimentStatus.ERROR
            level = VerificationLevel.UNCHECKED
            verified_obligations = []
            obligation_levels = {}
        elif summary.status is AbsenceClosureStatus.UNSUPPORTED:
            status = ExperimentStatus.UNSUPPORTED
            level = VerificationLevel.UNCHECKED
            verified_obligations = []
            obligation_levels = {}
        else:
            status = ExperimentStatus.PASSED
            # Verified component invariants are exposed in the summary, but the experiment does
            # not receive SYMBOLIC claim level until the complement is actually closed.
            level = VerificationLevel.UNCHECKED
            verified_obligations = []
            obligation_levels = {}
        output = {
            "proof_by_absence_status": summary.status.value,
            "claim_support": summary.completeness_verified,
            "verified_obligations": verified_obligations,
            "obligation_levels": obligation_levels,
            "missing_obligations": (
                [] if summary.completeness_verified else summary.target_obligations
            ),
            "invariant_count": len(summary.invariants),
            "verified_invariant_count": sum(item.verified for item in summary.invariants),
            "mining_operator_count": len(summary.mining_diagnostics),
            "mining_operator_errors": sum(
                item.status is InvariantMiningStatus.ERROR
                for item in summary.mining_diagnostics
            ),
            "attack_count": len(summary.attacks),
            "llm_attack_enabled": summary.llm_attack_enabled,
            "llm_attack_reasoning_effort": summary.llm_attack_reasoning_effort,
            "llm_attack_max_tokens": summary.llm_attack_max_tokens,
            "llm_attack_timeout_seconds": summary.llm_attack_timeout_seconds,
            "llm_attack_attempts": summary.llm_attack_attempts,
            "llm_attack_provider_invocations": summary.llm_attack_provider_invocations,
            "llm_attack_requests": summary.llm_attack_requests,
            "llm_attack_successful_requests": summary.llm_attack_successful_requests,
            "llm_attack_failed_requests": summary.llm_attack_failed_requests,
            "llm_attack_token_exhausted_requests": (
                summary.llm_attack_token_exhausted_requests
            ),
            "llm_attack_error": summary.llm_attack_error,
            "resolved_attack_count": sum(
                item.status == "refuted" and item.verified
                for item in summary.attack_resolutions
            ),
            "open_attack_ids": [
                item.attack_id
                for item in summary.attack_resolutions
                if item.status != "refuted" or not item.verified
            ],
            "exact_closure": summary.exact_closure,
            "completeness_verified": summary.completeness_verified,
            "proof_dag_nodes": summary.proof_dag_node_count,
            "proof_dag_edges": summary.proof_dag_edge_count,
            "confidence_ceiling": summary.confidence_ceiling,
            "certificate": summary.certificate,
        }
        return ExperimentResult(
            id=f"E-{summary.hypothesis_id}-proof-by-absence",
            hypothesis_id=summary.hypothesis_id,
            tool_name="proof_by_absence",
            status=status,
            score_delta=0.20 if summary.completeness_verified else 0.0,
            verification_level=level,
            output_data=output,
            error=summary.reason if status is ExperimentStatus.ERROR else None,
            notes=summary.reason,
        )


def _provider_usage_snapshot(
    provider: LLMProvider | None,
) -> LLMUsageSnapshot | None:
    if provider is None or not isinstance(provider, UsageReportingLLMProvider):
        return None
    try:
        return provider.usage_snapshot()
    except Exception:
        return None


def _provider_request_delta(
    provider: LLMProvider | None,
    before: LLMUsageSnapshot | None,
    *,
    success: bool,
) -> int:
    """Count actual provider API requests, including contract/length failures.

    Usage-reporting providers are authoritative and can distinguish a network request from a
    preflight budget rejection.  For a provider without usage telemetry, one completed invocation
    is the conservative observable unit.  A successful completion necessarily used at least one
    request even if a third-party telemetry implementation is stale.
    """

    after = _provider_usage_snapshot(provider)
    if before is not None and after is not None:
        delta = after.delta(before).api_requests
        return max(1, delta) if success else delta
    return 1


def _is_token_exhaustion_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "token_exhausted=true" in text or "finish_reason='length'" in text



def _parse_functional_equation(problem: ProblemSpec) -> ParsedFunctionalEquation | None:
    if problem.task_kind is not ProblemTaskKind.FUNCTIONAL_EQUATION:
        return None
    source = problem.original_text
    equation_text = _extract_display_equation(source)
    if equation_text is None or "=" not in equation_text:
        return None
    function_name = (
        problem.research_contract.target_function
        if problem.research_contract is not None
        else None
    ) or "g"
    left_text, right_text = equation_text.split("=", 1)
    variable_names = sorted(
        set(re.findall(r"\b[a-zA-Z]\b", _normalize_latex_expression(equation_text)))
        - {function_name}
    )
    # Keep common quantified variables; discard constants introduced by command names.
    variable_names = [name for name in variable_names if name not in {"R", "C", "N"}]
    if not variable_names:
        return None
    symbols = {name: sp.Symbol(name, real=True) for name in variable_names}
    local_dict: dict[str, Any] = {**symbols, function_name: sp.Function(function_name)}
    try:
        lhs = _safe_parse_expression(
            _normalize_latex_expression(left_text),
            local_dict=local_dict,
            evaluate=False,
        )
        rhs = _safe_parse_expression(
            _normalize_latex_expression(right_text),
            local_dict=local_dict,
            evaluate=False,
        )
    except (SyntaxError, TypeError, ValueError, sp.SympifyError):
        return None
    return ParsedFunctionalEquation(
        function_name=function_name,
        variables=tuple(symbols[name] for name in variable_names),
        lhs=lhs,
        rhs=rhs,
        source=equation_text,
    )


def _extract_display_equation(source: str) -> str | None:
    match = re.search(r"\\\[(.*?)\\\]", source, flags=re.DOTALL)
    if match is not None:
        return re.sub(r"\s+", "", match.group(1))
    # Conservative fallback: use the first line containing an equality.
    for line in source.splitlines():
        if "=" in line:
            return line.strip()
    return None


def _normalize_latex_expression(text: str) -> str:
    value = text
    for token in (
        "\\left",
        "\\right",
        "\\bigl",
        "\\bigr",
        "\\Bigl",
        "\\Bigr",
        "\\,",
        "\\!",
        "\\;",
    ):
        value = value.replace(token, "")
    value = value.replace("\\cdot", "*").replace("\\times", "*")
    value = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", value)
    value = re.sub(r"\^([A-Za-z0-9-]+)", r"**\1", value)
    value = value.replace("{", "(").replace("}", ")")
    value = value.replace("\\", "")
    return re.sub(r"\s+", "", value)


def _extract_latex_fractions(text: str) -> list[tuple[str, str]]:
    return [
        (numerator, denominator)
        for numerator, denominator, _, _ in _extract_latex_fraction_spans(text)
    ]


def _extract_latex_fraction_spans(
    text: str,
) -> list[tuple[str, str, int, int]]:
    results: list[tuple[str, str, int, int]] = []
    cursor = 0
    while True:
        start = text.find("\\frac", cursor)
        if start < 0:
            break
        cursor = start + 5
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        numerator, cursor_after_num = _read_braced(text, cursor)
        if numerator is None:
            continue
        denominator, cursor_after_den = _read_braced(text, cursor_after_num)
        if denominator is None:
            cursor = cursor_after_num
            continue
        results.append((numerator, denominator, start, cursor_after_den))
        cursor = cursor_after_den
    return results


def _extract_target_latex_fractions(text: str) -> list[tuple[str, str, str]]:
    """Return complete fraction sides together with the opposite equality context.

    This deliberately rejects fractions nested inside sums, floors, or products. The returned
    context is the text before the equality cue and is later checked for an integer-valued source;
    an unrelated floor elsewhere cannot certify divisibility of the target numerator.
    """

    results: list[tuple[str, str, str]] = []
    equality_cue = re.compile(
        r"(?:=|\b(?:is|equals|equal\s+to)\b|\b(?:равно|равняется)\b)\s*$",
        flags=re.IGNORECASE,
    )
    for numerator, denominator, start, end in _extract_latex_fraction_spans(text):
        prefix = text[:start].rstrip().rstrip("$ \t")
        cue = equality_cue.search(prefix)
        if cue is None:
            continue
        suffix = text[end:].lstrip()
        if suffix.startswith("$"):
            suffix = suffix[1:].lstrip()
        # The fraction must end the asserted side. Operators after it would make the modular
        # inference invalid.
        if suffix and suffix[0] not in ".,;:!?)]}\n":
            continue
        raw_opposite_side = prefix[: cue.start()].strip()
        # Bind the integrality witness to the immediate asserted clause, not arbitrary earlier
        # prose. Cross-sentence references require an explicit source-owned semantic convention.
        opposite_side = re.split(r"[.!?;\n]", raw_opposite_side)[-1].strip()
        results.append((numerator, denominator, opposite_side))
    return results


def _read_braced(text: str, start: int) -> tuple[str | None, int]:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text) or text[start] != "{":
        return None, start + 1
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
    return None, len(text)


def _normalize_latex_scalar(text: str) -> str:
    return _normalize_latex_expression(text).strip("()")


def _parse_polynomial(text: str) -> sp.Expr:
    normalized = _normalize_latex_expression(text)
    names = sorted(set(re.findall(r"[A-Za-z]+", normalized)))
    local_dict = {name: sp.Symbol(name, integer=True) for name in names}
    expression = _safe_parse_expression(
        normalized,
        local_dict=local_dict,
    )
    if not expression.is_polynomial(*expression.free_symbols):
        raise ValueError("not a polynomial")
    return expression




def _declared_search_domain(source: str, variable_name: str) -> sp.Set:
    """Infer only an explicit domain declaration for the searched variable.

    An unrelated occurrence of the word ``integer`` must not shrink a real search domain.
    Positivity is intentionally not imposed here; solving over the larger integer domain is
    conservative and cannot create a false completeness closure.
    """

    escaped = re.escape(variable_name)
    lowered = source.lower()
    patterns = (
        rf"(?:positive\s+)?integers?\s+\$?{escaped}\b",
        rf"\b{escaped}\b\s+(?:is|be)\s+(?:an?\s+)?(?:positive\s+)?integer\b",
        rf"{escaped}\s*(?:\\in|∈)\s*(?:\\mathbb\{{z\}}|ℤ)",
    )
    if any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in patterns):
        return sp.S.Integers
    return sp.S.Reals

def _safe_parse_expression(
    text: str,
    *,
    local_dict: dict[str, Any],
    evaluate: bool = True,
) -> sp.Expr:
    """Parse a small algebraic expression without exposing Python evaluation.

    SymPy's public ``parse_expr`` is based on ``eval`` and must not receive unrestricted problem
    text. The PBAE parser accepts only arithmetic over explicitly bound symbols/functions and a
    tiny SymPy constructor environment.
    """

    if not text or len(text) > _MAX_SOURCE_EXPRESSION_CHARS:
        raise ValueError("source expression is empty or too long")
    if "__" in text or any(token in text for token in ("'", '"', "[", "]", ";", ":", ".")):
        raise ValueError("unsafe source-expression syntax")
    if re.fullmatch(r"[A-Za-z0-9_+\-*/^(),\s]+", text) is None:
        raise ValueError("unsupported source-expression character")
    for exponent in re.findall(r"\*\*\(?([0-9]{1,6})\)?", text):
        if int(exponent) > _MAX_SOURCE_EXPONENT:
            raise ValueError("source exponent exceeds the PBAE safety limit")
    for literal in re.findall(r"(?<![A-Za-z_])[0-9]+", text):
        if len(literal) > 100:
            raise ValueError("integer literal exceeds the PBAE safety limit")

    allowed_names = set(local_dict)
    one_letter_names = {name for name in allowed_names if len(name) == 1}
    for identifier in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        if identifier in allowed_names:
            continue
        if identifier.isalpha() and identifier and all(
            character in one_letter_names for character in identifier
        ):
            continue
        raise ValueError(f"unbound identifier in source expression: {identifier}")

    expression = parse_expr(
        text,
        local_dict=local_dict,
        global_dict=dict(_SAFE_PARSE_GLOBALS),
        transformations=_TRANSFORMATIONS,
        evaluate=evaluate,
    )
    if int(sp.count_ops(expression, visual=False)) > _MAX_SOURCE_EXPRESSION_OPERATIONS:
        raise ValueError("source expression exceeds the PBAE operation limit")
    return expression

def _deduplicate_invariants(invariants: Iterable[AbsenceInvariant]) -> list[AbsenceInvariant]:
    output: list[AbsenceInvariant] = []
    seen: set[str] = set()
    for invariant in invariants:
        key = _digest(
            {
                "kind": invariant.kind,
                "statement": invariant.statement,
                "certificate": invariant.certificate,
            }
        )
        if key in seen:
            continue
        seen.add(key)
        output.append(invariant)
    return output


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())
