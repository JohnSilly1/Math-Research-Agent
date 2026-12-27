from __future__ import annotations

from math_research_agent.learning.linear_models import LinearPolicyModel, LinearValueModel
from math_research_agent.proof_search.models import ActionProposal, ProofState, TransitionResult
from math_research_agent.proof_search.protocols import ProofSearchEnvironment


class GuidedEnvironment:
    """Wrap an environment with CPU-trained policy priors and value estimates."""

    def __init__(
        self,
        base: ProofSearchEnvironment,
        *,
        policy: LinearPolicyModel | None = None,
        value: LinearValueModel | None = None,
        heuristic_blend: float = 0.25,
    ) -> None:
        if not 0.0 <= heuristic_blend <= 1.0:
            raise ValueError("heuristic_blend must be in [0, 1]")
        self.base = base
        self.policy = policy
        self.value = value
        self.heuristic_blend = heuristic_blend

    def initial_state(self) -> ProofState:
        return self.base.initial_state()

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        actions = list(self.base.legal_actions(state))
        if self.policy is None or not actions:
            return actions
        probabilities = self.policy.probabilities(
            state.description,
            [action.key for action in actions],
        )
        if not probabilities:
            return actions
        return [
            ActionProposal(
                key=action.key,
                label=action.label,
                prior=(
                    self.heuristic_blend * max(action.prior, 0.0)
                    + (1.0 - self.heuristic_blend) * probabilities.get(action.key, 0.0)
                ),
                metadata=action.metadata,
            )
            for action in actions
        ]

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        return self.base.transition(state, action)

    def evaluate(self, state: ProofState) -> float:
        heuristic = max(-1.0, min(1.0, float(self.base.evaluate(state))))
        if self.value is None:
            return heuristic
        learned = 2.0 * self.value.predict(state.description) - 1.0
        return self.heuristic_blend * heuristic + (1.0 - self.heuristic_blend) * learned
