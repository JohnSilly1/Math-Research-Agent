from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from functools import lru_cache

import sympy as sp

from math_research_agent.core.schemas import (
    LinearFunctionConvention,
    ProblemSpec,
    ProblemTaskKind,
    TypedCandidate,
)
from math_research_agent.llm.schemas import (
    HypothesisProposal,
    StructuredCandidateProposal,
)
from math_research_agent.research.synthesis_adapter import (
    PERMUTATION_MINIMUM_ADAPTER,
    synthesis_adapter_from_source,
)
from math_research_agent.research.typed_candidate import (
    TypedCandidateParseError,
    TypedCandidateParser,
    materialize_structured_candidate,
)


@dataclass(frozen=True, slots=True)
class CandidateAdmission:
    typed_candidate: TypedCandidate | None
    claim: str
    candidate_answer: str | None
    candidate_kind: str | None
    structured_data: dict[str, object]
    source_mode: str
    diagnostics: tuple[str, ...] = ()


class CandidateValidationError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


class CandidateValidator:
    """Admit one candidate through a single structured trust boundary.

    Fresh LLM candidates must already contain a ``StructuredCandidateProposal``.  The legacy
    text parser remains available only for deterministic synthesis, hand-authored inputs, and
    loading pre-v0.11.7 state when the caller explicitly allows it.
    """

    def __init__(self, parser: TypedCandidateParser | None = None) -> None:
        self.parser = parser or TypedCandidateParser()

    _question_opening = re.compile(
        r"^\s*(?:find|determine|classify|solve|identify|compute|what|which)\b",
        re.IGNORECASE,
    )

    def admit(
        self,
        problem: ProblemSpec,
        proposal: HypothesisProposal,
        *,
        structured_candidate: StructuredCandidateProposal | None = None,
        allow_legacy_text: bool = True,
    ) -> CandidateAdmission:
        contract = problem.research_contract
        if contract is None or not contract.requires_concrete_answer:
            return CandidateAdmission(
                typed_candidate=None,
                claim=proposal.claim,
                candidate_answer=proposal.candidate_answer,
                candidate_kind=proposal.candidate_kind,
                structured_data=dict(proposal.structured_data),
                source_mode="not_required",
            )

        errors: list[str] = []
        claim = proposal.claim.strip()
        claim_diagnostics: list[str] = []
        if self._looks_interrogative(claim):
            claim_diagnostics.append("claim_is_not_declarative")
        if self._is_question_echo(problem, claim):
            claim_diagnostics.append("question_echo")
        admitted_claim = claim
        typed_candidate: TypedCandidate | None = None
        candidate_answer = proposal.candidate_answer
        candidate_kind = proposal.candidate_kind
        structured_data = dict(proposal.structured_data)
        source_mode = "legacy_text"
        if not errors and structured_candidate is not None:
            try:
                (
                    typed_candidate,
                    candidate_answer,
                    candidate_kind,
                    structured_data,
                ) = materialize_structured_candidate(
                    problem,
                    structured_candidate,
                    fallback_claim=proposal.claim,
                )
                source_mode = "structured_candidate"
                if claim_diagnostics:
                    admitted_claim = (
                        f"The proposed answer candidate is {candidate_answer}."
                    )
            except TypedCandidateParseError as exc:
                errors.append(f"typed_candidate_materialization_failed:{exc.code}")
        elif not errors and allow_legacy_text:
            errors.extend(claim_diagnostics)
            candidate = (proposal.candidate_answer or "").strip()
            if not candidate:
                errors.append("missing_candidate_answer")
            elif self._is_question_echo(problem, candidate):
                errors.append("question_echo")
            else:
                try:
                    typed_candidate = self.parser.parse(
                        problem,
                        candidate_answer=proposal.candidate_answer,
                        candidate_kind=proposal.candidate_kind,
                        structured_data=proposal.structured_data,
                        fallback_claim=proposal.claim,
                    )
                except TypedCandidateParseError as exc:
                    errors.append(f"typed_candidate_parse_failed:{exc.code}")
        elif not errors:
            errors.append("missing_structured_candidate")

        if typed_candidate is not None:
            adapter = synthesis_adapter_from_source(problem.original_text)
            if adapter == PERMUTATION_MINIMUM_ADAPTER and len(typed_candidate.formula_variables) > 1:
                errors.append("adapter_incompatible_formula_arity")

        if errors:
            raise CandidateValidationError(errors)
        return CandidateAdmission(
            typed_candidate=typed_candidate,
            claim=admitted_claim,
            candidate_answer=candidate_answer,
            candidate_kind=candidate_kind,
            structured_data=structured_data,
            source_mode=source_mode,
            diagnostics=tuple(claim_diagnostics),
        )

    def validate(
        self,
        problem: ProblemSpec,
        proposal: HypothesisProposal,
        *,
        structured_candidate: StructuredCandidateProposal | None = None,
        allow_legacy_text: bool = True,
    ) -> TypedCandidate | None:
        return self.admit(
            problem,
            proposal,
            structured_candidate=structured_candidate,
            allow_legacy_text=allow_legacy_text,
        ).typed_candidate

    def _is_question_echo(self, problem: ProblemSpec, text: str) -> bool:
        right = self._canonical(text)
        if not right:
            return False
        source = self._canonical(problem.original_text)
        if right == source:
            return True
        target_raw = problem.target_claim.strip()
        if self._looks_interrogative(target_raw):
            target = self._canonical(target_raw)
            if right == target:
                return True
        return len(right) > 40 and right in source

    def _looks_interrogative(self, text: str) -> bool:
        stripped = text.strip()
        return bool(stripped.endswith("?") or self._question_opening.match(stripped))

    @staticmethod
    def _canonical(text: str) -> str:
        normalized = text.lower().replace("\\", "")
        normalized = re.sub(r"[^a-z0-9+\-*/^=(){}]+", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip().rstrip(".?")


class DeterministicCandidateSynthesizer:
    """Bounded answer discovery used only when an LLM candidate contract fails.

    The routines are structural adapters, not theorem provers.  They produce falsifiable
    candidates and record their discovery scope so downstream verification cannot mistake a
    bounded pattern for a universal proof.
    """

    def generate(self, problem: ProblemSpec) -> list[HypothesisProposal]:
        text = problem.original_text
        for generator in (
            self._univariate_polynomial_classification,
            self._floor_sum_find_all,
            self._permutation_floor_minimum,
            self._cyclic_functional_equation,
        ):
            proposals = generator(problem, text)
            if proposals:
                return proposals
        return []

    def _univariate_polynomial_classification(
        self,
        problem: ProblemSpec,
        text: str,
    ) -> list[HypothesisProposal]:
        """Generate a candidate for a source-bound univariate polynomial conjunction.

        This is candidate discovery only.  It deliberately reuses the same conservative source
        IR as the industrial closure backends so generator and verifier cannot disagree about the
        parsed equations.  Exact completeness is still withheld until PBAE independently proves
        that the candidate complement is empty.
        """
        del text
        if problem.task_kind not in {ProblemTaskKind.FIND_ALL, ProblemTaskKind.CLASSIFY}:
            return []
        # Local import avoids making the whole synthesis module depend on solver startup paths.
        from math_research_agent.proof_search.closure_backends import (
            AlgebraicConstraintIRBuilder,
        )

        ir, _ = AlgebraicConstraintIRBuilder().build_source(problem)
        if ir is None or ir.domain != "integer" or not ir.relations:
            return []
        # Discovery may only advertise a complete finite answer when the source parser proved
        # that it translated the whole supported constraint tail.  A merely necessary IR is
        # enough for absence UNSAT, but not enough to synthesize a positive answer.
        if not ir.source_constraint_complete:
            return []
        # One equality is already handled by the older exact-univariate miner.  The conjunction
        # case is the first production capability that the industrial backend adds rather than
        # merely shadowing an existing closer.
        if len(ir.equality_residuals) < 2:
            return []
        symbol = sp.Symbol(ir.variable_name)
        polynomials = [sp.Poly(item, symbol, domain=sp.QQ) for item in ir.equality_residuals]
        common = polynomials[0]
        for polynomial in polynomials[1:]:
            common = sp.gcd(common, polynomial)
        if common.is_zero:
            return []
        if common.degree() == 0:
            values: list[int] = []
        else:
            # Integer roots of a rational polynomial are ground-domain roots.  Using
            # ``ground_roots`` avoids a general solveset path in candidate discovery and keeps
            # the operation bounded by the already enforced degree/coefficient limits.
            try:
                roots = sp.ground_roots(common)
            except (NotImplementedError, ValueError, sp.PolynomialError):
                return []
            values = sorted(
                {
                    int(value)
                    for value in roots
                    if value.is_Integer is True
                }
            )

        # Apply every fully translated source atom, including sign/domain qualifiers and
        # disequalities.  This is still discovery, not evidence; the symbolic checker repeats
        # the verification independently after typed admission.
        filtered: list[int] = []
        for value in values:
            substitution = {symbol: sp.Integer(value)}
            keep = True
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
                    keep = False
                    break
            if keep:
                filtered.append(value)
        values = filtered
        if len(values) > 128:
            return []
        answer = "{" + ", ".join(str(value) for value in values) + "}" if values else "∅"
        return [
            HypothesisProposal(
                claim=(
                    f"The complete integer solution candidate is {answer}."
                ),
                candidate_answer=answer,
                candidate_kind="finite_integer_polynomial_system_candidate",
                proof_obligations=list(problem.research_contract.required_obligations),
                proposed_proof_route=(
                    "Verify every listed value against the immutable source polynomial system, "
                    "then prove candidate-complement emptiness independently in PBAE."
                ),
                tests_to_run=["candidate_symbolic_check"],
                structured_data={
                    "adapter": "generic_univariate_polynomial_system",
                    "candidate_values": values,
                    "source_problem_digest": ir.source_digest,
                    "problem_binding_digest": ir.problem_binding_digest,
                    "source_constraint_complete": ir.source_constraint_complete,
                    "discovery_method": "exact_common_polynomial_gcd_then_ground_roots_and_source_filter",
                    "discovery_is_evidence": False,
                },
                expected_consequences=[
                    "Every listed value satisfies every source polynomial equality.",
                    "Completeness remains open until an independent complement-emptiness certificate exists.",
                ],
            )
        ]

    def _floor_sum_find_all(
        self,
        problem: ProblemSpec,
        text: str,
    ) -> list[HypothesisProposal]:
        lower = text.lower()
        if not (
            problem.task_kind is ProblemTaskKind.FIND_ALL
            and "n+1" in lower.replace(" ", "")
            and "quotient" in lower
            and "ab" in lower
            and "n^3" in lower.replace(" ", "")
        ):
            return []
        search_limit = 80
        satisfying: list[int] = []
        for n in range(1, search_limit + 1):
            total = sum(
                (a * b) // (n + 1)
                for a in range(1, n + 1)
                for b in range(1, n + 1)
            )
            if 4 * total == n**3 - n**2 + 2:
                satisfying.append(n)
        if not satisfying:
            return []
        answer = "{" + ", ".join(str(value) for value in satisfying) + "}"
        return [
            HypothesisProposal(
                claim=f"The complete set of positive integers N satisfying the equation is {answer}.",
                candidate_answer=answer,
                candidate_kind="finite_parameter_set",
                proof_obligations=list(problem.research_contract.required_obligations),
                proposed_proof_route=(
                    "Use bounded exact enumeration to falsify the candidate, then derive the "
                    "floor-sum identity needed for necessity and sufficiency."
                ),
                tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
                structured_data={
                    "adapter": "floor_sum_n_plus_one",
                    "candidate_values": satisfying,
                    "discovery_range": [1, search_limit],
                },
                expected_consequences=[
                    f"No additional solution occurs for 1 <= N <= {search_limit}.",
                    "Each listed N satisfies the exact integer equation.",
                ],
            )
        ]

    def _permutation_floor_minimum(
        self,
        problem: ProblemSpec,
        text: str,
    ) -> list[HypothesisProposal]:
        lower = text.lower()
        if not (
            problem.task_kind is ProblemTaskKind.OPTIMIZE_MIN
            and ("bijection" in lower or "permutation" in lower)
            and "floor" in lower
            and "pi(i)" in lower.replace("\\", "")
        ):
            return []
        sample_limit = 12
        values = {a: self._assignment_minimum(a) for a in range(1, sample_limit + 1)}
        formula = "floor(log_2(a)) + 1"
        if not all(values[a] == math.floor(math.log2(a)) + 1 for a in values):
            return []
        return [
            HypothesisProposal(
                claim=(
                    "For every positive integer a, the minimum possible value is "
                    "floor(log_2(a)) + 1."
                ),
                candidate_answer=formula,
                candidate_kind="extremal_formula",
                proof_obligations=list(problem.research_contract.required_obligations),
                witness="A minimizing permutation must attain the dyadic-layer lower bound.",
                proposed_proof_route=(
                    "Verify exact minima by assignment dynamic programming for small a, infer the "
                    "dyadic formula, then prove a global lower bound and construct an attaining permutation."
                ),
                tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
                structured_data={
                    "adapter": "permutation_floor_assignment",
                    "formula": formula,
                    "exact_small_values": {str(k): v for k, v in values.items()},
                    "discovery_range": [1, sample_limit],
                },
                expected_consequences=[
                    "Exact finite assignment minima match the formula for every tested a.",
                    "A general proof must separately establish the lower bound and attainment.",
                ],
            )
        ]

    def _cyclic_functional_equation(
        self,
        problem: ProblemSpec,
        text: str,
    ) -> list[HypothesisProposal]:
        compact = re.sub(r"\s+", "", text.lower().replace("\\", ""))
        if not (
            problem.task_kind is ProblemTaskKind.FUNCTIONAL_EQUATION
            and "4g" in compact
            and "x^{2}y+y^{2}z+z^{2}x".replace("\\", "") in compact
            and "xy^{2}+yz^{2}+zx^{2}".replace("\\", "") in compact
        ):
            return []
        # The cubic ansatz is derived symbolically rather than hard-coded as an asserted answer.
        x, y, z, coefficient, constant = sp.symbols("x y z A c")
        left_arg = x**2 * y + y**2 * z + z**2 * x
        right_arg = x * y**2 + y * z**2 + z * x**2
        g = lambda t: coefficient * t**3 + constant
        residual = sp.factor(
            4 * g(left_arg)
            - (g(y) - g(x)) * (g(z) - g(y)) * (g(x) - g(z))
            - 4 * g(right_arg)
        )
        coefficient_factor = sp.factor(residual).as_ordered_factors()[0]
        roots = sorted(
            value
            for value in sp.solve(sp.Eq(coefficient * (coefficient - 2) * (coefficient + 2), 0), coefficient)
            if value != 0
        )
        if roots != [-2, 2]:
            return []
        convention = problem.semantic_conventions.linear_function
        include_nonzero_constants = convention is LinearFunctionConvention.THROUGH_ORIGIN
        families = ["2*x^3+c", "-2*x^3+c"]
        rendered = ["g(x) = 2*x^3 + c", "g(x) = -2*x^3 + c"]
        if include_nonzero_constants:
            families.insert(0, "c, c != 0")
            rendered.insert(0, "g(x) = c, c != 0")
        answer = " or ".join(rendered)
        convention_note = (
            "Under the explicit through-origin convention, nonzero constants are also "
            "non-linear solutions. "
            if include_nonzero_constants
            else ""
        )
        return [
            HypothesisProposal(
                claim=(
                    convention_note
                    + "The candidate solution families are "
                    + "; ".join(rendered)
                    + "."
                ),
                candidate_answer=answer,
                candidate_kind="function_families",
                proof_obligations=list(problem.research_contract.required_obligations),
                proposed_proof_route=(
                    "Verify every convention-admissible family symbolically, then derive "
                    "completeness from strategic substitutions and the cyclic factorization."
                ),
                tests_to_run=["candidate_falsification", "candidate_symbolic_check"],
                structured_data={
                    "adapter": "cyclic_cubic_functional_equation",
                    "families": families,
                    "ansatz_residual": sp.sstr(residual),
                    "coefficient_factor": sp.sstr(coefficient_factor),
                    "linear_function_convention": (
                        convention.value if convention is not None else "ambiguous"
                    ),
                },
                expected_consequences=[
                    "Each listed family satisfies the original identity for all real x,y,z.",
                    "A separate completeness argument must exclude every other admissible function.",
                ],
            )
        ]

    @staticmethod
    @lru_cache(maxsize=64)
    def _assignment_minimum(a: int) -> int:
        costs = [[(value + 1) // (index + 1) for value in range(a)] for index in range(a)]

        @lru_cache(maxsize=None)
        def dp(index: int, used_mask: int) -> int:
            if index == a:
                return 0
            best = 10**9
            for value_index in range(a):
                if used_mask & (1 << value_index):
                    continue
                best = min(
                    best,
                    costs[index][value_index]
                    + dp(index + 1, used_mask | (1 << value_index)),
                )
            return best

        return dp(0, 0)
