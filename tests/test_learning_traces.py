from __future__ import annotations

import json

import pytest

from math_research_agent.learning.linear_models import LinearPolicyModel, LinearValueModel
from math_research_agent.learning.traces import load_proof_transitions, transitions_from_rows

pytestmark = pytest.mark.unit


def _rows() -> list[dict[str, object]]:
    return [
        {
            "episode_id": "ep-1",
            "index": 0,
            "state": "prove divisibility",
            "action": "factor_expression",
            "next_state": "factored",
            "reward": 0.0,
            "terminal": False,
            "verified": True,
            "outcome": "open",
        },
        {
            "episode_id": "ep-1",
            "index": 1,
            "state": "factored",
            "action": "residue_exhaustion",
            "next_state": "proved",
            "reward": 1.0,
            "terminal": True,
            "verified": True,
            "outcome": "proved",
        },
    ]


def test_discounted_returns_do_not_label_unknown_as_false() -> None:
    transitions = transitions_from_rows(_rows(), discount=0.9)

    assert transitions[0].return_target == pytest.approx(0.9)
    assert transitions[1].return_target == pytest.approx(1.0)


def test_loader_understands_hash_chain_payload_shape(tmp_path) -> None:
    event = {
        "sequence": 0,
        "timestamp": "2024-01-01T00:00:00+00:00",
        "event_type": "proof_search_transition",
        "payload": {
            "timestamp": "2024-01-01T00:00:00+00:00",
            "event_type": "proof_search_transition",
            "payload": _rows()[0],
        },
        "previous_hash": "0" * 64,
        "algorithm": "sha256",
        "key_id": None,
        "event_hash": "1" * 64,
    }
    path = tmp_path / "audit.jsonl"
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")

    transitions = load_proof_transitions(path)
    assert len(transitions) == 1
    assert transitions[0].action == "factor_expression"


def test_linear_models_train_save_load_and_mask_actions(tmp_path) -> None:
    transitions = transitions_from_rows(_rows())
    value = LinearValueModel(64)
    policy = LinearPolicyModel(["factor_expression", "residue_exhaustion"], 64)

    value_metrics = value.train(transitions, epochs=5)
    policy_metrics = policy.train(transitions, epochs=5)
    assert value_metrics.examples == 2
    assert policy_metrics.examples == 2

    masked = policy.probabilities("state", ["residue_exhaustion", "illegal"])
    assert set(masked) == {"residue_exhaustion"}
    assert masked["residue_exhaustion"] == pytest.approx(1.0)

    value_path = tmp_path / "value.json"
    policy_path = tmp_path / "policy.json"
    value.save(value_path)
    policy.save(policy_path)
    assert LinearValueModel.load(value_path).predict("state") == pytest.approx(
        value.predict("state")
    )
    assert LinearPolicyModel.load(policy_path).probabilities(
        "state", ["factor_expression", "residue_exhaustion"]
    ) == pytest.approx(
        policy.probabilities("state", ["factor_expression", "residue_exhaustion"])
    )


def test_self_play_loop_trains_only_on_verified_environment_paths() -> None:
    from math_research_agent.learning.self_play import SelfPlayLoop, SelfPlayTask
    from math_research_agent.proof_search.models import (
        ActionProposal,
        ProofState,
        SearchLimits,
        SearchOutcome,
        TransitionResult,
    )

    class Environment:
        def initial_state(self) -> ProofState:
            return ProofState(key="root", description="root")

        def legal_actions(self, state: ProofState) -> list[ActionProposal]:
            return [ActionProposal(key="finish", label="finish")] if state.key == "root" else []

        def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
            return TransitionResult(
                state=ProofState(key="done", description="done", depth=1),
                outcome=SearchOutcome.PROVED,
                reward=1.0,
                verified=True,
            )

        def evaluate(self, state: ProofState) -> float:
            return 0.0

    loop = SelfPlayLoop(
        policy=LinearPolicyModel(["finish"], 64),
        value=LinearValueModel(64),
        search_limits=SearchLimits(max_iterations=4),
    )
    rounds = loop.run(
        [SelfPlayTask(id="task-1", environment_factory=Environment)],
        rounds=2,
        train_epochs=2,
    )

    assert len(rounds) == 2
    assert all(round_result.resolved_count == 1 for round_result in rounds)
    assert all(round_result.transition_count == 1 for round_result in rounds)
    assert all(round_result.transitions[0].verified for round_result in rounds)
