from __future__ import annotations

import re

from math_research_agent.core.schemas import MathDomain, ProblemSpec, SemanticConventions
from math_research_agent.llm.prompts import problem_analysis_prompt
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.schemas import ProblemAnalysisProposal
from math_research_agent.llm.sync import run_sync
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser, ParsedClaim
from math_research_agent.research.problem_decomposer import ProblemDecomposer


class ProblemAnalyzer:
    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        *,
        llm_enabled: bool = False,
        claim_parser: ClaimParser | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.llm_enabled = llm_enabled
        self.claim_parser = claim_parser or ClaimParser()
        self.problem_decomposer = ProblemDecomposer()
        self.llm_calls = 0
        self.last_llm_error: str | None = None

    def analyze(
        self,
        problem_text: str,
        *,
        semantic_conventions: SemanticConventions | None = None,
    ) -> ProblemSpec:
        cleaned = problem_text.strip()
        if not cleaned:
            raise ValueError("Problem text must not be empty.")
        if self.llm_enabled and self.llm_provider is not None:
            self.llm_calls += 1
            try:
                proposal = run_sync(
                    self.llm_provider.complete_json(
                        problem_analysis_prompt(cleaned),
                        ProblemAnalysisProposal,
                    )
                )
                spec = ProblemSpec(
                    original_text=cleaned,
                    semantic_conventions=semantic_conventions or SemanticConventions(),
                    **proposal.model_dump(),
                )
                return self.problem_decomposer.decompose(spec)
            except Exception as exc:
                self.last_llm_error = str(exc)
        fallback = self._analyze_rule_based(cleaned).model_copy(
            update={
                "semantic_conventions": semantic_conventions or SemanticConventions(),
            },
            deep=True,
        )
        return self.problem_decomposer.decompose(fallback)

    def _analyze_rule_based(self, cleaned: str) -> ProblemSpec:
        target_claim = self._extract_target_claim(cleaned)
        parsed_claim = self.claim_parser.parse(target_claim)
        requested_output = self._requested_output(cleaned)
        domain = self._classify_domain(cleaned, parsed_claim)
        objects = self._extract_objects(cleaned, parsed_claim)
        assumptions = self._extract_assumptions(cleaned, parsed_claim)
        constraints = self._extract_constraints(cleaned, parsed_claim)

        return ProblemSpec(
            original_text=cleaned,
            domain=domain,
            objects=objects,
            assumptions=assumptions,
            constraints=constraints,
            target_claim=target_claim,
            requested_output=requested_output,
            recommended_tools=self._recommended_tools(parsed_claim, requested_output),
            ambiguities=(
                parsed_claim.ambiguities
                if parsed_claim.kind == ClaimKind.UNKNOWN
                else []
            ),
        )

    def _classify_domain(self, text: str, parsed_claim: ParsedClaim) -> MathDomain:
        if parsed_claim.kind in {
            ClaimKind.DIVISIBILITY,
            ClaimKind.PRIMALITY_UNIVERSAL,
        }:
            return MathDomain.NUMBER_THEORY
        if parsed_claim.kind == ClaimKind.POLYNOMIAL_EQUATION:
            return MathDomain.ALGEBRA
        if parsed_claim.kind == ClaimKind.INEQUALITY:
            return MathDomain.INEQUALITY

        lower = text.lower()
        compact = lower.replace("\\", "")

        # Structural domain markers must precede generic words such as ``integer`` or
        # ``positive``.  Otherwise a permutation optimization is misclassified as number
        # theory and a functional equation written in LaTeX can fall through to UNKNOWN.
        if any(
            marker in compact
            for marker in (
                "bijection",
                "permutation",
                "combinator",
                "number of ways",
                "how many",
            )
        ):
            return MathDomain.COMBINATORICS
        if (
            re.search(r"\bfind\s+all\s+functions?\b", lower)
            or "functional equation" in lower
            or re.search(r"[fg]\s*:\s*[^\n]+(?:rightarrow|->|→)[^\n]+", compact)
        ):
            return MathDomain.ALGEBRA
        if lower.lstrip().startswith("solve") or (
            "=" in lower and re.search(r"\bx(?:\^|\*\*|\^\{)2", compact)
        ):
            return MathDomain.ALGEBRA
        if any(
            keyword in lower
            for keyword in ("divisible", "prime", "modulo", "mod ", "floor", "quotient")
        ):
            return MathDomain.NUMBER_THEORY
        if any(
            keyword in lower
            for keyword in (">=", "<=", "inequality", "nonnegative")
        ):
            return MathDomain.INEQUALITY
        if any(keyword in lower for keyword in ("recurrence", "sequence", "first terms")):
            return MathDomain.SEQUENCES
        if any(keyword in lower for keyword in ("count", "ways")):
            return MathDomain.COMBINATORICS
        if any(keyword in lower for keyword in ("equation", "polynomial")):
            return MathDomain.ALGEBRA
        if "integer" in lower:
            return MathDomain.NUMBER_THEORY
        return MathDomain.UNKNOWN

    def _extract_target_claim(self, text: str) -> str:
        return self.claim_parser.parse(text).normalized_claim

    def _extract_objects(self, text: str, parsed_claim: ParsedClaim) -> list[str]:
        objects: list[str] = []
        if parsed_claim.kind == ClaimKind.DIVISIBILITY and parsed_claim.variables:
            return [f"integer {parsed_claim.variables[0]}"]
        if parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
            if parsed_claim.premise == "odd":
                return ["odd integers"]
            if parsed_claim.premise == "prime":
                return ["prime integers"]
            if parsed_claim.expression and parsed_claim.variables:
                return [f"integer {parsed_claim.variables[0]}"]
            if parsed_claim.premise is not None:
                return [f"{parsed_claim.premise} integers"]
        if parsed_claim.kind == ClaimKind.POLYNOMIAL_EQUATION:
            return [f"variable {variable}" for variable in parsed_claim.variables]
        if parsed_claim.kind == ClaimKind.INEQUALITY:
            return [f"real {variable}" for variable in parsed_claim.variables]

        for match in re.finditer(
            r"(?:every|all|any|for all|for every)?\s*integers?\s+([a-z])\b",
            text,
            re.IGNORECASE,
        ):
            obj = f"integer {match.group(1)}"
            if obj not in objects:
                objects.append(obj)
        if "n^3" in text or "n**3" in text:
            obj = "integer n"
            if obj not in objects:
                objects.append(obj)
        if re.search(r"\ball odd numbers\b", text, re.IGNORECASE):
            objects.append("odd integers")
        if re.search(r"\bn\^2\s*\+\s*n\s*\+\s*41\b", text, re.IGNORECASE):
            obj = "integer n"
            if obj not in objects:
                objects.append(obj)
        if ">=" in text or "<=" in text:
            for symbol in ("a", "b"):
                if re.search(rf"\b{symbol}\^2\b", text):
                    obj = f"real {symbol}"
                    if obj not in objects:
                        objects.append(obj)
        if re.search(r"\bx\^2\b", text):
            objects.append("variable x")
        return objects

    def _extract_assumptions(self, text: str, parsed_claim: ParsedClaim) -> list[str]:
        assumptions: list[str] = []
        if parsed_claim.kind == ClaimKind.DIVISIBILITY:
            assumptions.append(f"{parsed_claim.variables[0]} is an integer")
            assumptions.append("claim is universally quantified over integers")
            return assumptions
        if parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
            assumptions.append("claim is universally quantified over integers")
            if parsed_claim.premise is not None:
                assumptions.append(f"premise requires a {parsed_claim.premise} integer")
            return assumptions
        if parsed_claim.kind == ClaimKind.INEQUALITY:
            return ["variables are real numbers"]

        if re.search(r"\bintegers?\s+n\b", text, re.IGNORECASE):
            assumptions.append("n is an integer")
        if re.search(r"\bfor (every|all) integers? n\b", text, re.IGNORECASE):
            assumptions.append("claim is universally quantified over integers")
        if re.search(r"\ball odd numbers\b", text, re.IGNORECASE):
            assumptions.append("numbers under discussion are odd integers")
            assumptions.append("claim is universally quantified over odd integers")
        if re.search(r"\bn\^2\s*\+\s*n\s*\+\s*41\b", text, re.IGNORECASE):
            assumptions.append("n is an integer")
            assumptions.append("claim is universally quantified over integers")
        if ">=" in text or "<=" in text:
            assumptions.append("variables are real numbers")
        return assumptions

    def _extract_constraints(self, text: str, parsed_claim: ParsedClaim) -> list[str]:
        constraints: list[str] = []
        if parsed_claim.kind == ClaimKind.DIVISIBILITY:
            variable = parsed_claim.variables[0] if parsed_claim.variables else "n"
            return [f"for every integer {variable}"]
        if parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
            if parsed_claim.premise is not None:
                return [f"for every {parsed_claim.premise} integer"]
            return ["for every integer n"]

        if re.search(r"\bfor (every|all) integers? n\b", text, re.IGNORECASE):
            constraints.append("for every integer n")
        if re.search(r"\ball odd numbers\b", text, re.IGNORECASE):
            constraints.append("for every odd integer")
        return constraints

    def _requested_output(self, text: str) -> str:
        lower = text.lower().lstrip()
        if lower.startswith(("prove", "show")):
            return "proof"
        if lower.startswith("find counterexample"):
            return "counterexample"
        if lower.startswith("solve"):
            return "solution"
        return "analysis"

    def _recommended_tools(self, parsed_claim: ParsedClaim, requested_output: str) -> list[str]:
        if parsed_claim.kind == ClaimKind.DIVISIBILITY:
            return ["brute_force", "counterexample_search", "symbolic"]
        if parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
            return ["counterexample_search"]
        if parsed_claim.kind == ClaimKind.POLYNOMIAL_EQUATION and requested_output == "solution":
            return ["algebra_solve"]
        if parsed_claim.kind == ClaimKind.POLYNOMIAL_EQUATION:
            return []
        if parsed_claim.kind == ClaimKind.INEQUALITY:
            return ["inequality_rewrite"]
        return ["counterexample_search"]
