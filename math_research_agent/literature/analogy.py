from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from pydantic import Field

from math_research_agent.core.schemas import StrictBaseModel
from math_research_agent.literature.schemas import ArxivPaper, LiteratureMatch
from math_research_agent.literature.store import SQLiteLiteratureStore
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.sync import run_sync
from math_research_agent.proof_search.stress import LemmaStressTester, StressReport
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


class StructuralSignature(StrictBaseModel):
    domain: str = Field(min_length=1)
    claim_kind: str = Field(min_length=1)
    quantifier: str = Field(min_length=1)
    object_types: list[str] = Field(default_factory=list)
    operators: list[str] = Field(default_factory=list)
    invariants: list[str] = Field(default_factory=list)
    proof_obligations: list[str] = Field(default_factory=list)
    lexical_terms: list[str] = Field(default_factory=list)

    @property
    def retrieval_query(self) -> str:
        parts = [
            self.claim_kind,
            *self.object_types,
            *self.operators,
            *self.invariants,
            *self.proof_obligations,
            *self.lexical_terms[:16],
        ]
        return " ".join(dict.fromkeys(item for item in parts if item)).strip()


class AnalogyProposal(StrictBaseModel):
    source_paper_id: str = Field(min_length=1)
    source_domain: str = Field(min_length=1)
    target_domain: str = Field(min_length=1)
    source_technique: str = Field(min_length=1, max_length=4_000)
    structural_correspondence: list[str] = Field(default_factory=list, max_length=16)
    adaptation_steps: list[str] = Field(default_factory=list, max_length=24)
    generated_hypothesis: str | None = Field(default=None, max_length=20_000)
    falsification_tests: list[str] = Field(default_factory=list, max_length=16)
    risks: list[str] = Field(default_factory=list, max_length=16)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    planning_context_only: bool = True


class AnalogyProposalBatch(StrictBaseModel):
    proposals: list[AnalogyProposal] = Field(default_factory=list, max_length=32)


@dataclass(slots=True)
class AnalogyAssessment:
    id: str
    proposal: AnalogyProposal
    source_paper: ArxivPaper
    retrieval_similarity: float
    structurally_foreign: bool
    hypothesis_parseable: bool
    stress_report: StressReport | None = None
    accepted_for_planning: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def generated_hypothesis_verified(self) -> bool:
        return bool(self.stress_report is not None and self.stress_report.passed)

    def to_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "proposal": self.proposal.model_dump(mode="json"),
            "source_paper_id": self.source_paper.id,
            "retrieval_similarity": self.retrieval_similarity,
            "structurally_foreign": self.structurally_foreign,
            "hypothesis_parseable": self.hypothesis_parseable,
            "generated_hypothesis_verified": self.generated_hypothesis_verified,
            "stress": (
                {
                    "status": self.stress_report.status.value,
                    "passed": self.stress_report.passed,
                    "reason": self.stress_report.reason,
                    "counterexample": self.stress_report.counterexample,
                    "certificate": self.stress_report.certificate,
                }
                if self.stress_report is not None
                else None
            ),
            "accepted_for_planning": self.accepted_for_planning,
            "metadata": self.metadata,
        }


class StructuralSignatureExtractor:
    """Build a retrieval signature from typed structure, not only surface text."""

    DOMAIN_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("geometry", ("triangle", "circle", "angle", "collinear", "concyclic", "geometry")),
        ("combinatorics", ("graph", "coloring", "permutation", "subset", "pigeonhole")),
        ("analysis", ("limit", "continuous", "integral", "derivative", "series", "measure")),
        ("algebra", ("polynomial", "equation", "identity", "factor", "ring", "field")),
        ("number_theory", ("integer", "prime", "divisible", "modulo", "residue", "gcd")),
    )

    def extract(self, problem: str, *, declared_domain: str | None = None) -> StructuralSignature:
        parsed = ClaimParser().parse(problem)
        tokens = _terms(problem)
        domain = declared_domain or self._infer_domain(tokens, parsed.kind)
        object_types: list[str] = []
        operators: list[str] = []
        invariants: list[str] = []
        obligations: list[str] = []

        if parsed.kind == ClaimKind.DIVISIBILITY:
            object_types.extend(["integer polynomial", "residue classes"])
            operators.extend(["factorization", "modular reduction"])
            invariants.append(f"divisibility modulo {abs(parsed.modulus or 0)}")
            obligations.extend(["universal proof", "counterexample exclusion"])
        elif parsed.kind == ClaimKind.POLYNOMIAL_EQUATION:
            object_types.append("polynomial identity")
            operators.extend(["normal form", "symbolic rewriting"])
            invariants.append("equality under substitution")
        elif parsed.kind == ClaimKind.INEQUALITY:
            object_types.append("real polynomial inequality")
            operators.extend(["order", "sum of squares", "convexity"])
            invariants.append("nonnegativity")
        elif parsed.kind == ClaimKind.PRIMALITY_UNIVERSAL:
            object_types.extend(["integer sequence", "prime predicate"])
            operators.extend(["factorization", "congruence obstruction"])
            obligations.extend(["universal proof", "counterexample search"])
        else:
            object_types.append("untyped mathematical object")
            obligations.append("formalize claim")

        symbol_operators = []
        for symbol, name in (("=", "equality"), ("<=", "order"), (">=", "order"), ("^", "power")):
            if symbol in problem:
                symbol_operators.append(name)
        operators.extend(symbol_operators)
        return StructuralSignature(
            domain=domain,
            claim_kind=parsed.kind.value,
            quantifier=parsed.quantifier.value,
            object_types=list(dict.fromkeys(object_types)),
            operators=list(dict.fromkeys(operators)),
            invariants=list(dict.fromkeys(invariants)),
            proof_obligations=list(dict.fromkeys(obligations)),
            lexical_terms=tokens[:32],
        )

    def _infer_domain(self, tokens: list[str], kind: ClaimKind) -> str:
        scores = {
            domain: sum(token in terms for token in tokens)
            for domain, terms in self.DOMAIN_TERMS
        }
        if kind in {ClaimKind.DIVISIBILITY, ClaimKind.PRIMALITY_UNIVERSAL}:
            scores["number_theory"] = scores.get("number_theory", 0) + 3
        elif kind == ClaimKind.POLYNOMIAL_EQUATION:
            scores["algebra"] = scores.get("algebra", 0) + 3
        elif kind == ClaimKind.INEQUALITY:
            scores["algebra"] = scores.get("algebra", 0) + 1
        best = max(scores.items(), key=lambda item: (item[1], item[0]))
        return best[0] if best[1] > 0 else "unknown"


class CrossDomainAnalogyEngine:
    """Convert foreign-domain literature into falsifiable planning proposals.

    Literature and LLM output remain planning context. A generated hypothesis is marked verified
    only when an optional ``LemmaStressTester`` obtains an independent certificate.
    """

    def __init__(
        self,
        *,
        store: SQLiteLiteratureStore,
        llm_provider: LLMProvider,
        stress_tester: LemmaStressTester | None = None,
        signature_extractor: StructuralSignatureExtractor | None = None,
    ) -> None:
        self.store = store
        self.llm_provider = llm_provider
        self.stress_tester = stress_tester
        self.signature_extractor = signature_extractor or StructuralSignatureExtractor()

    def find_analogies(
        self,
        problem: str,
        *,
        declared_domain: str | None = None,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[AnalogyAssessment]:
        signature = self.signature_extractor.extract(problem, declared_domain=declared_domain)
        matches = self.store.search(
            signature.retrieval_query or problem,
            top_k=max(top_k * 3, top_k),
            min_similarity=min_similarity,
            excluded_domain=signature.domain,
        )
        matches = matches[:top_k]
        if not matches:
            return []
        prompt = self._prompt(problem, signature, matches)
        batch = run_sync(self.llm_provider.complete_json(prompt, AnalogyProposalBatch))
        papers = {match.paper.id: match for match in matches}
        assessments: list[AnalogyAssessment] = []
        for proposal in batch.proposals:
            match = papers.get(proposal.source_paper_id)
            if match is None:
                continue
            source_domain = infer_paper_domain(match.paper)
            structurally_foreign = source_domain != signature.domain
            parseable = False
            stress: StressReport | None = None
            if proposal.generated_hypothesis:
                parsed = ClaimParser().parse(proposal.generated_hypothesis)
                parseable = parsed.kind != ClaimKind.UNKNOWN
                if parseable and self.stress_tester is not None:
                    stress = self.stress_tester.stress(proposal.generated_hypothesis)
            assessment = AnalogyAssessment(
                id=_analogy_id(problem, proposal),
                proposal=proposal,
                source_paper=match.paper,
                retrieval_similarity=match.similarity,
                structurally_foreign=structurally_foreign,
                hypothesis_parseable=parseable,
                stress_report=stress,
                accepted_for_planning=structurally_foreign,
                metadata={
                    "target_signature": signature.model_dump(mode="json"),
                    "literature_is_evidence": False,
                    "llm_analogy_is_evidence": False,
                },
            )
            self.store.save_analogy_payload(assessment.id, assessment.to_payload())
            assessments.append(assessment)
        return sorted(
            assessments,
            key=lambda item: (
                not item.generated_hypothesis_verified,
                -item.proposal.confidence,
                -item.retrieval_similarity,
                item.id,
            ),
        )

    def _prompt(
        self,
        problem: str,
        signature: StructuralSignature,
        matches: Iterable[LiteratureMatch],
    ) -> str:
        papers = [
            {
                "id": match.paper.id,
                "domain": infer_paper_domain(match.paper),
                "title": match.paper.title,
                "abstract": match.paper.abstract[:3_000],
                "categories": match.paper.categories,
                "retrieval_similarity": match.similarity,
            }
            for match in matches
        ]
        return (
            "Construct cross-domain mathematical analogies. The papers are planning context, "
            "not evidence for the target problem. For each proposal, identify an explicit "
            "structural correspondence, adaptation steps, risks, and falsification tests. "
            "Generate a standalone typed hypothesis only when the bridge yields one. Never "
            "claim the target is proved. Use only source_paper_id values supplied below.\n\n"
            f"Target problem:\n{problem}\n\n"
            f"Target structural signature:\n{signature.model_dump_json(indent=2)}\n\n"
            f"Foreign-domain papers:\n{json.dumps(papers, ensure_ascii=False, indent=2)}"
        )


def infer_paper_domain(paper: ArxivPaper) -> str:
    categories = [item.casefold() for item in paper.categories]
    mapping = (
        ("number_theory", ("math.nt",)),
        ("algebraic_geometry", ("math.ag",)),
        ("analysis", ("math.ca", "math.fa", "math.ap", "math.pr")),
        ("geometry", ("math.dg", "math.mg", "math.gt")),
        ("combinatorics", ("math.co",)),
        ("logic", ("math.lo", "cs.lo")),
        ("spectral_theory", ("math.sp",)),
        ("physics", ("math-ph", "hep-", "quant-ph")),
        ("computer_science", ("cs.",)),
    )
    for domain, prefixes in mapping:
        if any(category.startswith(prefix) for category in categories for prefix in prefixes):
            return domain
    return "unknown"


def _terms(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.casefold())))


def _analogy_id(problem: str, proposal: AnalogyProposal) -> str:
    payload = json.dumps(
        [problem, proposal.source_paper_id, proposal.source_technique, proposal.generated_hypothesis],
        ensure_ascii=False,
        sort_keys=True,
    )
    return f"AN-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"
