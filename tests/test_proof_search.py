from __future__ import annotations

import pytest

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import ExperimentStatus, ProofSearchOutcome, VerificationLevel
from math_research_agent.proof_search.dag import ProofDAG
from math_research_agent.proof_search.engine import ProofMCTS
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchLimits,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.proof_search.service import ProofSearchService

pytestmark = pytest.mark.unit


class ToyEnvironment:
    def initial_state(self) -> ProofState:
        return ProofState(key="root", description="root")

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        if state.key == "root":
            return [
                ActionProposal(key="slow", label="slow", prior=0.1),
                ActionProposal(key="finish", label="finish", prior=0.9),
            ]
        return []

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        if action.key == "finish":
            return TransitionResult(
                state=ProofState(key="done", description="done", depth=1),
                outcome=SearchOutcome.PROVED,
                reward=1.0,
                verified=True,
                reason="verified terminal",
            )
        return TransitionResult(
            state=ProofState(key="slow-state", description="slow", depth=1),
            outcome=SearchOutcome.OPEN,
            reward=0.0,
            verified=True,
        )

    def evaluate(self, state: ProofState) -> float:
        return 0.0


def test_dag_merges_transpositions_but_keeps_edge_statistics_local() -> None:
    dag = ProofDAG(ProofState(key="root", description="root"))
    transition = TransitionResult(
        state=ProofState(key="same", description="same", depth=1),
        verified=True,
    )
    first, created_first = dag.add_transition(
        dag.root_id,
        ActionProposal(key="a", label="a"),
        transition,
        normalized_prior=0.5,
    )
    second, created_second = dag.add_transition(
        dag.root_id,
        ActionProposal(key="b", label="b"),
        transition,
        normalized_prior=0.5,
    )

    assert created_first is True
    assert created_second is False
    assert dag.edges[first].target_id == dag.edges[second].target_id
    dag.edges[first].visit_count = 3
    assert dag.edges[second].visit_count == 0


def test_puct_search_returns_verified_terminal_path() -> None:
    result = ProofMCTS(
        ToyEnvironment(),
        SearchLimits(max_iterations=5, random_seed=0),
    ).search()

    assert result.outcome == SearchOutcome.PROVED
    assert [edge.action.key for edge in result.best_path] == ["finish"]
    assert result.best_path[-1].verified is True


def test_divisibility_service_proves_true_claim_symbolically() -> None:
    service = ProofSearchService(SearchLimits(max_iterations=8), max_modulus=16)
    summary, experiment = service.run(
        "n^3 - n is divisible by 6 for every integer n",
        hypothesis_id="H1",
    )

    assert summary.outcome == ProofSearchOutcome.SYMBOLIC_PROOF
    assert experiment is not None
    assert experiment.status == ExperimentStatus.SYMBOLIC_SUPPORT
    assert experiment.verification_level == VerificationLevel.SYMBOLIC
    assert len(experiment.output_data["residue_evidence"]) == 6


def test_divisibility_service_refutes_false_claim_with_validated_counterexample() -> None:
    service = ProofSearchService(SearchLimits(max_iterations=8), max_modulus=16)
    summary, experiment = service.run(
        "n^2 + 1 is divisible by 2 for every integer n",
        hypothesis_id="H1",
    )

    assert summary.outcome == ProofSearchOutcome.COUNTEREXAMPLE
    assert experiment is not None
    assert experiment.status == ExperimentStatus.COUNTEREXAMPLE_FOUND
    assert experiment.output_data["counterexample_validated"] is True
    assert experiment.counterexample is not None


def test_agent_integration_is_feature_flagged_and_reported() -> None:
    config = AgentConfig(
        proof_search_enabled=True,
        proof_search_iterations=8,
        proof_search_timeout_seconds=2.0,
        proof_search_max_modulus=16,
    )
    report = MathResearchAgent(config=config).run(
        "Prove that n^3 - n is divisible by 6 for every integer n."
    )

    assert report.proof_search_summary.outcome == ProofSearchOutcome.SYMBOLIC_PROOF
    assert any(experiment.tool_name == "proof_dag_search" for experiment in report.experiments)
    assert "## Proof-state search" in report.markdown
    assert report.verification_level >= VerificationLevel.SYMBOLIC
