from __future__ import annotations

from typing import Protocol, Sequence

from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    TransitionResult,
)


class ProofSearchEnvironment(Protocol):
    """Typed boundary between generic MCTS and domain-specific mathematics."""

    def initial_state(self) -> ProofState:
        """Return the root state."""

    def legal_actions(self, state: ProofState) -> Sequence[ActionProposal]:
        """Return legal, action-masked proposals for ``state``."""

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        """Apply one action and verify the transition deterministically."""

    def evaluate(self, state: ProofState) -> float:
        """Estimate expected resolution reward in [-1, 1] for a nonterminal state."""
