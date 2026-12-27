from __future__ import annotations

import re

from math_research_agent.core.schemas import (
    LinearFunctionConvention,
    ProblemSpec,
    ProblemTaskKind,
    ResearchContract,
    SideConditionContract,
    SideConditionSemantics,
)


class ProblemDecomposer:
    """Derive an executable research contract from the user's mathematical task.

    The original system treated every problem as if it already were a declarative theorem.
    That is correct for ``prove that P`` but structurally wrong for synthesis tasks such as
    ``find all``, ``determine the minimum``, and functional equations.  This decomposer is
    deterministic and therefore cannot invent an answer; it only states what a candidate must
    contain and which obligations have to be checked before the candidate can be supported.
    """

    def decompose(self, problem: ProblemSpec) -> ProblemSpec:
        kind = self.classify(problem)
        contract = self._contract_for(kind, problem)
        return problem.model_copy(
            update={
                "task_kind": kind,
                "research_contract": contract,
            },
            deep=True,
        )

    def classify(self, problem: ProblemSpec) -> ProblemTaskKind:
        # Task semantics are policy. Derive them from the immutable user source first; an LLM-
        # produced target/assumption must never override an explicit source command.
        source = re.sub(r"\s+", " ", problem.original_text.lower()).strip()
        source_kind = self._classify_text(source, original_text=problem.original_text)
        if source_kind is not ProblemTaskKind.UNKNOWN:
            return source_kind

        # Parsed target/requested-output fields are only a fallback for terse sources with no
        # recognizable command. They cannot override an explicit classification above.
        fallback = re.sub(
            r"\s+",
            " ",
            " ".join([problem.target_claim, problem.requested_output]).lower(),
        ).strip()
        fallback_kind = self._classify_text(fallback, original_text="")
        if fallback_kind is not ProblemTaskKind.UNKNOWN:
            return fallback_kind
        if problem.requested_output.lower().strip() in {"proof", "a proof"}:
            return ProblemTaskKind.PROVE
        return ProblemTaskKind.UNKNOWN

    @staticmethod
    def _classify_text(compact: str, *, original_text: str) -> ProblemTaskKind:
        if re.search(r"\bfind\s+all\s+functions?\b", compact) or (
            "function" in compact
            and "for all real" in compact
            and ("find all" in compact or "determine all" in compact)
        ):
            return ProblemTaskKind.FUNCTIONAL_EQUATION
        if re.search(r"\b(find|determine)\s+(?:the\s+)?minimum\b", compact) or re.search(
            r"\bminimum possible value\b", compact
        ):
            return ProblemTaskKind.OPTIMIZE_MIN
        if re.search(r"\b(find|determine)\s+(?:the\s+)?maximum\b", compact) or re.search(
            r"\bmaximum possible value\b", compact
        ):
            return ProblemTaskKind.OPTIMIZE_MAX
        if re.search(r"\b(find|determine)\s+all\b", compact):
            return ProblemTaskKind.FIND_ALL
        if re.search(r"\bclassif(?:y|ication)\b", compact):
            return ProblemTaskKind.CLASSIFY
        if original_text and re.match(r"^\s*solve\b", original_text, re.IGNORECASE):
            return ProblemTaskKind.SOLVE_EQUATION
        if original_text and re.match(
            r"^\s*(prove|show|verify|demonstrate|establish)\b",
            original_text,
            re.IGNORECASE,
        ):
            return ProblemTaskKind.PROVE
        return ProblemTaskKind.UNKNOWN

    def _contract_for(
        self,
        kind: ProblemTaskKind,
        problem: ProblemSpec,
    ) -> ResearchContract:
        if kind is ProblemTaskKind.PROVE:
            return ResearchContract(
                task_kind=kind,
                requires_concrete_answer=False,
                candidate_shape="a declarative theorem statement",
                required_obligations=["prove_claim"],
            )
        if kind is ProblemTaskKind.FIND_ALL:
            return ResearchContract(
                task_kind=kind,
                requires_concrete_answer=True,
                candidate_shape=(
                    "an explicit finite set, formula, congruence condition, or iff-condition "
                    "describing every admissible parameter"
                ),
                required_obligations=[
                    "candidate_sufficiency",
                    "candidate_necessity",
                    "candidate_completeness",
                ],
                search_variables=self._parameter_names(problem),
            )
        if kind is ProblemTaskKind.FUNCTIONAL_EQUATION:
            target_function = self._functional_target_name(problem.original_text)
            return ResearchContract(
                task_kind=kind,
                requires_concrete_answer=True,
                candidate_shape="one or more explicit function families with all parameters named",
                required_obligations=[
                    "candidate_satisfaction",
                    "side_conditions",
                    "candidate_completeness",
                ],
                search_variables=[target_function] if target_function else ["function"],
                target_function=target_function,
                side_conditions=self._functional_side_conditions(problem),
            )
        if kind in {ProblemTaskKind.OPTIMIZE_MIN, ProblemTaskKind.OPTIMIZE_MAX}:
            direction = "minimum" if kind is ProblemTaskKind.OPTIMIZE_MIN else "maximum"
            bound_obligation = "global_lower_bound" if direction == "minimum" else "global_upper_bound"
            return ResearchContract(
                task_kind=kind,
                requires_concrete_answer=True,
                candidate_shape=(
                    f"an explicit formula for the {direction}, plus a witness/extremizer when possible"
                ),
                required_obligations=[bound_obligation, "attainment"],
                search_variables=self._parameter_names(problem),
                objective_direction=direction,
            )
        if kind is ProblemTaskKind.SOLVE_EQUATION:
            # A typed equation is already executable by the existing algebra solver.  Do not
            # force answer synthesis before that solver runs; its verified roots are the answer.
            return ResearchContract(
                task_kind=kind,
                requires_concrete_answer=False,
                candidate_shape="a typed equation whose verified roots form the answer",
                required_obligations=[],
                search_variables=self._parameter_names(problem),
            )
        if kind is ProblemTaskKind.CLASSIFY:
            return ResearchContract(
                task_kind=kind,
                requires_concrete_answer=True,
                candidate_shape="an explicit exhaustive classification",
                required_obligations=["candidate_sufficiency", "candidate_completeness"],
                search_variables=self._parameter_names(problem),
            )
        return ResearchContract(
            task_kind=kind,
            requires_concrete_answer=False,
            candidate_shape="a declarative falsifiable mathematical claim",
            required_obligations=["obtain_executable_claim"],
            diagnostics=["Task type could not be classified deterministically."],
        )


    @staticmethod
    def _functional_target_name(source: str) -> str | None:
        """Extract the named unknown function from immutable source text.

        This is verifier policy, not an LLM interpretation.  A structured proposal for ``f``
        must not be executed as a solution to a problem asking for ``g``.
        """

        normalized = source.replace("\\colon", ":")
        patterns = (
            r"\b(?:find|determine)\s+all\s+functions?\s+([A-Za-z][A-Za-z0-9_]*)\s*(?::|\()",
            r"\bfunctions?\s+([A-Za-z][A-Za-z0-9_]*)\s*(?::|\()",
            r"\b([A-Za-z][A-Za-z0-9_]*)\s*:\s*(?:ℝ|R|\\mathbb\{R\})\s*(?:→|->|\\to)",
        )
        for pattern in patterns:
            match = re.search(pattern, normalized, flags=re.IGNORECASE)
            if match is not None:
                return match.group(1).lower()
        return None

    @staticmethod
    def _functional_side_conditions(problem: ProblemSpec) -> list[SideConditionContract]:
        # Side-condition semantics are verifier policy and therefore come only from the
        # immutable source. Parsed assumptions/constraints may be LLM interpretations and are
        # evidence neither of the author's convention nor of mathematical truth.
        text = problem.original_text
        lowered = text.lower()
        if "not a linear function" not in lowered and "not linear" not in lowered:
            return []

        explicit_convention = problem.semantic_conventions.linear_function
        if explicit_convention is LinearFunctionConvention.AFFINE_DEGREE_AT_MOST_ONE:
            return [
                SideConditionContract(
                    kind="exclude_linear_functions",
                    source_text="not a linear function",
                    semantics=SideConditionSemantics.EXPLICIT,
                    interpretation="exclude_affine_degree_at_most_one",
                    diagnostics=["Semantic convention supplied by the benchmark or caller."],
                )
            ]
        if explicit_convention is LinearFunctionConvention.THROUGH_ORIGIN:
            return [
                SideConditionContract(
                    kind="exclude_linear_functions",
                    source_text="not a linear function",
                    semantics=SideConditionSemantics.EXPLICIT,
                    interpretation="exclude_through_origin_linear",
                    diagnostics=["Semantic convention supplied by the benchmark or caller."],
                )
            ]

        # The phrase "linear function" is convention-dependent in olympiad sources: it can
        # mean x -> ax (linear-algebra convention) or x -> ax+b (school affine convention).
        # A deterministic verifier must not silently choose one and then reject valid families.
        explicit_affine = bool(
            re.search(
                r"linear\s+(?:function\s+)?(?:means|is|of\s+the\s+form)\s+"
                r"(?:g\(x\)\s*=\s*)?[a-z]\s*\*?\s*x\s*\+\s*[a-z]",
                lowered,
            )
        )
        explicit_origin = bool(
            re.search(
                r"linear\s+(?:function\s+)?(?:means|is|of\s+the\s+form)\s+"
                r"(?:g\(x\)\s*=\s*)?[a-z]\s*\*?\s*x(?:\b|\s*$)",
                lowered,
            )
        )
        if explicit_affine and not explicit_origin:
            return [
                SideConditionContract(
                    kind="exclude_linear_functions",
                    source_text="not a linear function",
                    semantics=SideConditionSemantics.EXPLICIT,
                    interpretation="exclude_affine_degree_at_most_one",
                )
            ]
        if explicit_origin and not explicit_affine:
            return [
                SideConditionContract(
                    kind="exclude_linear_functions",
                    source_text="not a linear function",
                    semantics=SideConditionSemantics.EXPLICIT,
                    interpretation="exclude_through_origin_linear",
                )
            ]
        return [
            SideConditionContract(
                kind="exclude_linear_functions",
                source_text="not a linear function",
                semantics=SideConditionSemantics.AMBIGUOUS,
                alternatives=[
                    "exclude_through_origin_linear",
                    "exclude_affine_degree_at_most_one",
                ],
                diagnostics=[
                    "The source does not define whether 'linear' means ax or ax+b; "
                    "side-condition verification is withheld until the convention is fixed."
                ],
            )
        ]

    @staticmethod
    def _parameter_names(problem: ProblemSpec) -> list[str]:
        # Prefer immutable source syntax over analyzer-produced object labels. The latter may
        # over-tokenize inequalities (for example treating "find all integers n such that" as
        # six variables), which is dangerous once solver backends rely on quantifier scope.
        source = problem.original_text
        source_patterns = (
            r"\b(?:find|determine)\s+all\s+(?:(?:positive|negative|nonnegative|non-negative)\s+)?integer\s+pairs?\s*\(([^)]+)\)",
            r"\b(?:find|determine)\s+all\s+(?:(?:positive|negative|nonnegative|non-negative)\s+)?(?:integers?|reals?|real\s+numbers?)\b\s+([A-Za-z][A-Za-z0-9_]*)\b",
            r"\b(?:find|determine)\s+all\s+([A-Za-z][A-Za-z0-9_]*)\s*(?:∈|\\in|\bin\b)\s*(?:ℤ|ℝ|\\mathbb\{[ZR]\}|[ZR]\b)",
            r"\b(?:find|determine)\s+all\s+([A-Za-z][A-Za-z0-9_]*)\s+such\s+that\b",
        )
        for index, pattern in enumerate(source_patterns):
            match = re.search(pattern, source, flags=re.IGNORECASE)
            if match is None:
                continue
            captured = match.group(1)
            if index == 0:
                tuple_names = [
                    item.strip()
                    for item in captured.split(",")
                    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", item.strip())
                ]
                if tuple_names:
                    return tuple_names[:8]
            elif re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", captured):
                return [captured]

        names: list[str] = []
        joined = " ".join(problem.objects)
        for match in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]*)\b", joined):
            token = match.group(1)
            if token.lower() in {
                "integer",
                "positive",
                "real",
                "function",
                "ordered",
                "pairs",
                "variable",
                "numbers",
            }:
                continue
            if token not in names:
                names.append(token)
        return names[:8]
