from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class SearchOutcome(StrEnum):
    OPEN = "open"
    PROVED = "proved"
    REFUTED = "refuted"
    DEAD_END = "dead_end"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TIMEOUT = "timeout"
    UNSUPPORTED = "unsupported"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ProofState:
    """Canonical proof-search state supplied by an environment.

    ``key`` must be stable for semantically equivalent states. ``description`` is only
    diagnostic text; search identity is based exclusively on ``key``.
    """

    key: str
    description: str
    depth: int = 0
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True, slots=True)
class ActionProposal:
    """One legal action with a policy prior.

    The action key is environment-defined and must be stable within one search.
    Priors are normalized by the search engine after invalid actions are removed.
    """

    key: str
    label: str
    prior: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True, slots=True)
class TransitionResult:
    state: ProofState
    outcome: SearchOutcome = SearchOutcome.OPEN
    reward: float = 0.0
    verified: bool = False
    reason: str = ""
    certificate: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProofEdge:
    id: str
    source_id: str
    target_id: str
    action: ActionProposal
    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    virtual_loss: float = 0.0
    outcome: SearchOutcome = SearchOutcome.OPEN
    verified: bool = False
    reason: str = ""
    certificate: dict[str, Any] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


@dataclass(slots=True)
class ProofNode:
    id: str
    state: ProofState
    incoming_edge_ids: set[str] = field(default_factory=set)
    outgoing_edge_ids: list[str] = field(default_factory=list)
    expanded: bool = False
    terminal_outcome: SearchOutcome = SearchOutcome.OPEN
    terminal_reward: float = 0.0
    value_estimate: float = 0.0
    expansion_error: str | None = None
    invalidation_reason: str | None = None
    invalidation_certificate: dict[str, Any] = field(default_factory=dict)

    @property
    def terminal(self) -> bool:
        return self.terminal_outcome in {
            SearchOutcome.PROVED,
            SearchOutcome.REFUTED,
            SearchOutcome.DEAD_END,
            SearchOutcome.ERROR,
        }


@dataclass(frozen=True, slots=True)
class SearchLimits:
    max_iterations: int = 128
    max_nodes: int = 2_000
    max_edges: int = 8_000
    max_depth: int = 32
    timeout_seconds: float = 10.0
    max_actions_per_node: int = 16
    c_puct: float = 1.25
    discount: float = 0.99
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if self.max_nodes < 1:
            raise ValueError("max_nodes must be >= 1")
        if self.max_edges < 1:
            raise ValueError("max_edges must be >= 1")
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if self.max_actions_per_node < 1:
            raise ValueError("max_actions_per_node must be >= 1")
        if self.c_puct < 0:
            raise ValueError("c_puct must be >= 0")
        if not 0 < self.discount <= 1:
            raise ValueError("discount must be in (0, 1]")
