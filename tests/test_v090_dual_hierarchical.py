from __future__ import annotations

from pathlib import Path
import hashlib

import pytest

from math_research_agent.core.schemas import LeanCheckResult, ProofSearchMode, ProofSearchOutcome, VerificationLevel
from math_research_agent.learning.curriculum import (
    CurriculumBand,
    CurriculumDisposition,
    CurriculumProblem,
    ReflectiveCurriculum,
    build_incremental_solver,
)
from math_research_agent.proof_search.divisibility import DivisibilityProofEnvironment
from math_research_agent.proof_search.dual import DualOutcome, DualProofSearch, DualSearchLimits
from math_research_agent.proof_search.hierarchical import DefaultSubgoalEnvironmentResolver
from math_research_agent.proof_search.lemmas import AbductiveLemmaGenerator
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchLimits,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib, ProofCompressor
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.service import ProofSearchService
from math_research_agent.research.claim_parser import ClaimParser

pytestmark = pytest.mark.integration


class LemmaDependentProofEnvironment:
    def __init__(self, lemma_key: str) -> None:
        self.lemma_key = lemma_key

    def initial_state(self) -> ProofState:
        return ProofState(key="proof-root", description="proof root")

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        if state.key == "proof-root":
            return [ActionProposal(key="use-lemma", label="use lemma", prior=1.0)]
        return []

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        return TransitionResult(
            state=ProofState(
                key="depends-on-false-lemma",
                description="branch using a candidate lemma",
                depth=1,
                metadata={"depends_on_lemmas": [self.lemma_key]},
            ),
            outcome=SearchOutcome.OPEN,
            verified=True,
            reason="The branch explicitly depends on the candidate lemma.",
        )

    def evaluate(self, state: ProofState) -> float:
        return 0.0


class LemmaRefutationEnvironment:
    def __init__(self, lemma_key: str) -> None:
        self.lemma_key = lemma_key

    def initial_state(self) -> ProofState:
        return ProofState(key="ref-root", description="refutation root")

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        return [ActionProposal(key="find-witness", label="find witness", prior=1.0)]

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        certificate = {
            "certificate_type": "counterexample_to_lemma",
            "target_kind": "lemma",
            "target_key": self.lemma_key,
            "assignment": {"n": 40},
            "counterexample": {"n": 40, "value": 1681},
            "verifier": "test-verifier",
        }
        return TransitionResult(
            state=ProofState(key="lemma-refuted", description="lemma refuted", depth=1),
            outcome=SearchOutcome.REFUTED,
            reward=1.0,
            verified=True,
            reason="Validated counterexample to the intermediate lemma.",
            certificate=certificate,
        )

    def evaluate(self, state: ProofState) -> float:
        return 0.0


def test_dual_search_prunes_proof_branch_from_verified_lemma_counterexample() -> None:
    lemma_key = "lemma:bad"
    result = DualProofSearch(
        LemmaDependentProofEnvironment(lemma_key),
        LemmaRefutationEnvironment(lemma_key),
        search_limits=SearchLimits(max_iterations=4, timeout_seconds=2.0),
        dual_limits=DualSearchLimits(max_total_iterations=2, timeout_seconds=2.0),
    ).search()

    assert result.outcome == DualOutcome.UNRESOLVED
    assert len(result.killed_proof_nodes) == 1
    killed = result.proof_result.dag.nodes[result.killed_proof_nodes[0]]
    assert killed.terminal_outcome == SearchOutcome.DEAD_END
    assert lemma_key in result.shared_knowledge.invalid_lemma_keys()
    assert result.exchange_events[0]["target_kind"] == "lemma"


def test_dual_search_exchanges_plural_necessary_conditions_before_refutation_turn() -> None:
    parsed = ClaimParser().parse(
        "n^2 + n + 1 is divisible by 6 for every integer n"
    )
    result = DualProofSearch(
        DivisibilityProofEnvironment(parsed, max_modulus=16),
        DivisibilityRefutationEnvironment(parsed, max_modulus=16),
        search_limits=SearchLimits(
            max_iterations=4,
            timeout_seconds=2.0,
            max_actions_per_node=8,
        ),
        dual_limits=DualSearchLimits(max_total_iterations=2, timeout_seconds=2.0),
    ).search()

    condition_events = [
        event
        for event in result.exchange_events
        if event["event"] == "necessary_condition_exchange"
    ]
    assert {event["condition_key"] for event in condition_events} == {
        "divisibility:n**2 + n + 1:n:2",
        "divisibility:n**2 + n + 1:n:3",
    }
    targeted_edges = [
        edge
        for edge in result.refutation_result.dag.edges.values()
        if edge.action.metadata.get("targeted") is True
    ]
    assert targeted_edges
    assert all(edge.action.key.startswith("scan_residue:") for edge in targeted_edges)
    assert all(edge.certificate.get("targeted_by_conditions") for edge in targeted_edges)


def test_hierarchical_search_composes_prime_power_certificates() -> None:
    summary, experiment = ProofSearchService(
        SearchLimits(max_iterations=32, timeout_seconds=3.0),
        max_modulus=32,
        mode=ProofSearchMode.HIERARCHICAL_DUAL,
        lemma_invention_enabled=True,
    ).run(
        "n^3 - n is divisible by 6 for every integer n",
        hypothesis_id="H1",
    )

    assert summary.outcome == ProofSearchOutcome.SYMBOLIC_PROOF
    assert summary.mode == ProofSearchMode.HIERARCHICAL_DUAL
    assert {item.id for item in summary.subgoals} >= {"divisor-2", "divisor-3", "compose-target"}
    assert summary.certificate["method"] == "hierarchical_modulus_composition"
    assert summary.refutation_iterations >= 2
    assert summary.admitted_invented_lemma_count >= 2
    assert experiment is not None
    assert experiment.verification_level == VerificationLevel.SYMBOLIC


def test_hierarchical_search_propagates_counterexample_from_target_necessary_lemma() -> None:
    summary, experiment = ProofSearchService(
        SearchLimits(max_iterations=16, timeout_seconds=3.0),
        max_modulus=16,
        mode=ProofSearchMode.HIERARCHICAL_DUAL,
    ).run(
        "n^2 + n + 1 is divisible by 6 for every integer n",
        hypothesis_id="H1",
    )

    assert summary.outcome == ProofSearchOutcome.COUNTEREXAMPLE
    assert experiment is not None
    assert experiment.counterexample is not None
    assert experiment.counterexample["n"] == 0


def test_abductive_lemmas_are_admitted_only_after_independent_verification() -> None:
    generator = AbductiveLemmaGenerator(
        resolver=DefaultSubgoalEnvironmentResolver(max_modulus=32),
        limits=SearchLimits(max_iterations=16, timeout_seconds=2.0),
    )
    results = generator.propose_and_verify(
        "factor the expression",
        "n^3 - n is divisible by 6 for every integer n",
    )

    assert results
    admitted = [item for item in results if item.admitted]
    assert len(admitted) >= 3
    assert all(item.level == VerificationLevel.SYMBOLIC for item in admitted)
    assert {item.certificate.get("method") for item in admitted} >= {
        "complete_residue_exhaustion",
        "polynomial_normal_form",
    }


def test_personal_mathlib_keeps_symbolic_and_formal_levels_separate(tmp_path: Path) -> None:
    database = tmp_path / "personal.sqlite"
    library = PersonalMathlib(database)
    try:
        symbolic = library.add_symbolic_lemma(
            statement="n^3 - n is divisible by 6 for every integer n",
            certificate={
                "method": "complete_residue_exhaustion",
                "expression": "n**3 - n",
                "variable": "n",
                "modulus": 6,
                "residue_evidence": [
                    {
                        "residue": residue,
                        "value": residue**3 - residue,
                        "remainder": (residue**3 - residue) % 6,
                    }
                    for residue in range(6)
                ],
            },
            source_problem="source",
        )
        assert symbolic.verification_level == VerificationLevel.SYMBOLIC

        rejected = LeanCheckResult(
            accepted=False,
            return_code=1,
            checker_name="lean-cli",
            source_sha256="0" * 64,
        )
        with pytest.raises(ValueError):
            library.add_formal_lemma(
                statement="x = x",
                lean_name="self_eq",
                lean_source="theorem self_eq (x : Nat) : x = x := by rfl",
                checker_result=rejected,
                source_problem="source",
            )

        lean_source = "theorem self_eq (x : Nat) : x = x := by rfl"
        accepted = rejected.model_copy(
            update={
                "accepted": True,
                "return_code": 0,
                "source_sha256": hashlib.sha256(lean_source.encode("utf-8")).hexdigest(),
            }
        )
        formal = library.add_formal_lemma(
            statement="x = x",
            lean_name="self_eq",
            lean_source=lean_source,
            checker_result=accepted,
            source_problem="source",
        )
        assert formal.verification_level == VerificationLevel.FORMAL
        exported = library.export_lean_module(tmp_path / "PersonalMathlib.lean")
        text = exported.read_text(encoding="utf-8")
        assert "theorem self_eq" in text
        assert "n^3 - n" not in text
    finally:
        library.close()


class FixedGenerator:
    def generate(self) -> CurriculumProblem:
        return CurriculumProblem(
            id="fixed",
            statement="n^3 - n is divisible by 6 for every integer n",
        )


def test_reflective_curriculum_uses_one_verified_run_and_keeps_frontier_item() -> None:
    curriculum = ReflectiveCurriculum(
        generator=FixedGenerator(),
        solver=build_incremental_solver(max_iterations=32, timeout_seconds=2.0),
        band=CurriculumBand(min_resolved_iterations=4, max_resolved_iterations=10),
    )
    item = curriculum.generate_episode()

    assert item.disposition == CurriculumDisposition.ACCEPTED
    assert item.outcome == SearchOutcome.PROVED
    assert item.iterations == 6
    assert len(item.trace) == 6
    assert item.trace[-1]["terminal"] is True


def test_proof_compressor_mines_repeated_verified_action_macro(tmp_path: Path) -> None:
    library = PersonalMathlib(tmp_path / "traces.sqlite")
    try:
        solver = build_incremental_solver(max_iterations=32, timeout_seconds=2.0)
        for index in range(3):
            problem = CurriculumProblem(
                id=f"p-{index}",
                statement="n^3 - n is divisible by 6 for every integer n",
            )
            result = solver(problem)
            library.record_search_trace(problem=f"copy-{index}", result=result, run_id=f"r-{index}")
        macros = ProofCompressor(library).mine_macros(
            min_occurrences=3,
            min_steps=2,
            max_steps=3,
        )
        assert macros
        assert macros[0].occurrences == 3
        assert len(macros[0].actions) >= 2
    finally:
        library.close()
