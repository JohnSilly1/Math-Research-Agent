from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from math_research_agent.core.schemas import LeanCheckResult, LeanTranslation, VerificationLevel
from math_research_agent.formal.cache import CachingLeanTacticDriver, SQLiteLeanTacticCache
from math_research_agent.formal.tactic_search import LeanTacticObservation
from math_research_agent.literature.analogy import (
    AnalogyProposalBatch,
    CrossDomainAnalogyEngine,
    StructuralSignatureExtractor,
)
from math_research_agent.literature.schemas import ArxivPaper
from math_research_agent.literature.store import SQLiteLiteratureStore
from math_research_agent.llm.mock_provider import MockLLMProvider
from math_research_agent.open_problems.forcing import AdversarialForcer
from math_research_agent.open_problems.models import (
    FrontierNodeStatus,
    NecessityStatus,
    OpenProblemActionType,
    OpenProblemDefinition,
)
from math_research_agent.open_problems.service import OpenProblemEnvironment, OpenProblemResearchService
from math_research_agent.open_problems.workspace import OpenProblemWorkspace
from math_research_agent.proof_search.divisibility import DivisibilityProofEnvironment
from math_research_agent.proof_search.engine import ProofMCTS
from math_research_agent.proof_search.frontier import (
    FrontierDirection,
    FrontierStatus,
    LemmaFrontierExplorer,
    RuleBasedFrontierModifier,
)
from math_research_agent.proof_search.hierarchical import DefaultSubgoalEnvironmentResolver
from math_research_agent.proof_search.models import SearchLimits
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.stress import LemmaStressTester
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


def _proof_resolver(statement: str):
    return DefaultSubgoalEnvironmentResolver(max_modulus=128)(statement)


def _refutation_resolver(statement: str):
    parsed = ClaimParser().parse(statement)
    if parsed.kind != ClaimKind.DIVISIBILITY:
        return None
    return DivisibilityRefutationEnvironment(parsed, max_modulus=128)


def _seed_symbolic_lemma(library: PersonalMathlib, statement: str):
    parsed = ClaimParser().parse(statement)
    result = ProofMCTS(
        DivisibilityProofEnvironment(parsed, max_modulus=128),
        SearchLimits(max_iterations=64, timeout_seconds=5.0),
    ).search()
    assert result.best_path
    return library.add_symbolic_lemma(
        statement=statement,
        certificate=result.best_path[-1].certificate,
        source_problem=statement,
    )


@pytest.mark.integration
def test_frontier_search_refutes_and_admits_stronger_candidates(tmp_path: Path) -> None:
    library = PersonalMathlib(tmp_path / "personal.sqlite")
    try:
        parent = _seed_symbolic_lemma(
            library,
            "n^3 - n is divisible by 2 for every integer n",
        )
        stress = LemmaStressTester(
            proof_resolver=_proof_resolver,
            refutation_resolver=_refutation_resolver,
            library=library,
            proof_limits=SearchLimits(max_iterations=128, timeout_seconds=5.0),
            refutation_limits=SearchLimits(max_iterations=64, timeout_seconds=5.0),
        )
        explorer = LemmaFrontierExplorer(
            library=library,
            stress_tester=stress,
            modifier=RuleBasedFrontierModifier(max_modulus=64),
        )
        attempts = explorer.push_boundary(
            parent,
            FrontierDirection.STRENGTHEN_CONCLUSION,
            max_candidates=2,
        )
        by_statement = {item.candidate.statement: item for item in attempts}
        assert any("divisible by 4" in key for key in by_statement)
        admitted = [item for item in attempts if item.status == FrontierStatus.ADMITTED]
        assert len(admitted) == 1
        assert "divisible by 6" in admitted[0].candidate.statement
        assert admitted[0].admitted_lemma is not None
        assert any(item.status in {FrontierStatus.REFUTED, FrontierStatus.WEAKENED} for item in attempts)
        assert len(list(library.iter_frontier_attempts())) == 2
    finally:
        library.close()


@pytest.mark.unit
def test_structural_signature_is_typed_not_only_lexical() -> None:
    signature = StructuralSignatureExtractor().extract(
        "Prove that n^3 - n is divisible by 6 for every integer n."
    )
    assert signature.domain == "number_theory"
    assert signature.claim_kind == "divisibility"
    assert "modular reduction" in signature.operators
    assert "universal proof" in signature.proof_obligations


@pytest.mark.integration
def test_cross_domain_analogy_excludes_target_domain_and_stress_tests_hypothesis(
    tmp_path: Path,
) -> None:
    store = SQLiteLiteratureStore(tmp_path / "literature.sqlite")
    try:
        nt = ArxivPaper(
            id="paper-nt",
            title="A number theoretic divisibility method",
            abstract="Residues and divisibility of integer polynomials.",
            categories=["math.NT"],
            entry_url="https://example.test/nt",
        )
        analysis = ArxivPaper(
            id="paper-fa",
            title="Spectral decompositions and invariant subspaces",
            abstract="A decomposition method isolates invariant components before recombination.",
            categories=["math.FA"],
            entry_url="https://example.test/fa",
        )
        store.upsert_many([nt, analysis])
        provider = MockLLMProvider(
            json_responses={
                AnalogyProposalBatch.__name__: {
                    "proposals": [
                        {
                            "source_paper_id": "paper-fa",
                            "source_domain": "analysis",
                            "target_domain": "number_theory",
                            "source_technique": "decompose into invariant components and recombine",
                            "structural_correspondence": [
                                "invariant components correspond to prime-power divisibility obligations"
                            ],
                            "adaptation_steps": ["prove divisibility by 2", "prove divisibility by 3"],
                            "generated_hypothesis": "n^3 - n is divisible by 6 for every integer n",
                            "falsification_tests": ["search residues modulo 6"],
                            "risks": ["the analogy may be superficial"],
                            "confidence": 0.8,
                            "planning_context_only": True,
                        }
                    ]
                }
            }
        )
        stress = LemmaStressTester(
            proof_resolver=_proof_resolver,
            refutation_resolver=_refutation_resolver,
            proof_limits=SearchLimits(max_iterations=64, timeout_seconds=5.0),
            refutation_limits=SearchLimits(max_iterations=64, timeout_seconds=5.0),
        )
        engine = CrossDomainAnalogyEngine(
            store=store,
            llm_provider=provider,
            stress_tester=stress,
        )
        results = engine.find_analogies(
            "Prove that n^3 - n is divisible by 6 for every integer n.",
            top_k=2,
        )
        assert len(results) == 1
        assert results[0].source_paper.id == "paper-fa"
        assert results[0].structurally_foreign
        assert results[0].generated_hypothesis_verified
        assert len(list(store.iter_analogy_payloads())) == 1
    finally:
        store.close()


@pytest.mark.integration
def test_open_problem_workspace_runs_refutation_then_proof_with_checkpointing(tmp_path: Path) -> None:
    workspace = OpenProblemWorkspace(tmp_path / "workspace.sqlite")
    try:
        env = OpenProblemEnvironment(
            workspace=workspace,
            proof_resolver=_proof_resolver,
            refutation_resolver=_refutation_resolver,
            proof_limits=SearchLimits(max_iterations=64, timeout_seconds=5.0),
            refutation_limits=SearchLimits(max_iterations=64, timeout_seconds=5.0),
        )
        root = env.initialize(
            OpenProblemDefinition(
                id="demo",
                title="Divisibility research environment",
                statement="n^3 - n is divisible by 6 for every integer n",
                domain="number_theory",
            )
        )
        cycle = OpenProblemResearchService(env).run_cycle(
            "demo",
            max_actions=2,
            allowed_action_types={
                OpenProblemActionType.ATTEMPT_REFUTATION,
                OpenProblemActionType.ATTEMPT_PROOF,
            },
        )
        assert cycle.actions_executed == 2
        updated = workspace.get_node(root.id)
        assert updated is not None
        assert updated.status == FrontierNodeStatus.PROVED
        assert updated.verification_level == VerificationLevel.SYMBOLIC
        events = list(workspace.iter_events("demo"))
        assert len(events) >= 3
    finally:
        workspace.close()


@pytest.mark.integration
def test_adversarial_forcer_distinguishes_plan_bottleneck_from_mathematical_necessity(
    tmp_path: Path,
) -> None:
    workspace = OpenProblemWorkspace(tmp_path / "workspace.sqlite")
    try:
        workspace.add_problem(
            OpenProblemDefinition(
                id="p",
                title="Research map",
                statement="target statement",
                domain="unknown",
            )
        )
        a = workspace.add_frontier_node(problem_id="p", statement="lemma A")
        b = workspace.add_frontier_node(problem_id="p", statement="lemma B")
        workspace.add_plan(problem_id="p", name="plan one", node_ids=[a.id])
        report = AdversarialForcer(workspace).force_necessity("p", a.id)
        assert report.status == NecessityStatus.CURRENT_PLAN_BOTTLENECK
        assert report.structural_necessity_only
        assert not report.mathematical_necessity_proved

        workspace.update_node(
            b.id,
            status=FrontierNodeStatus.PROVED,
            verification_level=VerificationLevel.SYMBOLIC,
            certificate={"method": "test_certificate"},
        )
        workspace.add_plan(problem_id="p", name="verified alternative", node_ids=[b.id])
        report2 = AdversarialForcer(workspace).force_necessity("p", a.id)
        assert report2.status == NecessityStatus.ALTERNATIVE_VERIFIED
    finally:
        workspace.close()


class _CountingDriver:
    def __init__(self) -> None:
        self.calls = 0

    def inspect(self, translation, tactics, *, timeout_seconds):
        del timeout_seconds
        self.calls += 1
        source = f"{translation.theorem_statement}|{'|'.join(tactics)}"
        check = LeanCheckResult(
            accepted=False,
            return_code=1,
            stderr="unsolved goals",
            checker_name="fake-lean",
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            command=["fake-lean"],
        )
        return LeanTacticObservation(
            valid=True,
            solved=False,
            goals=("⊢ True",),
            exact_check=check,
            prefix_check=check,
            exact_source=source,
            diagnostic_source=source + "|diagnostic",
            reason="valid prefix",
        )


@pytest.mark.unit
def test_persistent_lean_prefix_cache_avoids_duplicate_driver_calls(tmp_path: Path) -> None:
    cache = SQLiteLeanTacticCache(tmp_path / "lean-cache.sqlite", checker_fingerprint="fake-v1")
    try:
        base = _CountingDriver()
        driver = CachingLeanTacticDriver(base, cache)
        translation = LeanTranslation(
            theorem_name="t",
            theorem_statement="theorem t : True",
            imports=["Mathlib"],
            translator="test",
            source_claim="True",
        )
        first = driver.inspect(translation, ["simp"], timeout_seconds=10)
        second = driver.inspect(translation, ["simp"], timeout_seconds=10)
        assert first.valid and second.valid
        assert base.calls == 1
        assert second.reason.startswith("cache hit:")
        assert cache.stats() == {"entries": 1, "hits": 1}
    finally:
        cache.close()
