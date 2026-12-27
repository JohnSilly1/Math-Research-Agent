from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Callable, Iterable, Protocol

import sympy as sp

from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchLimits,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser, parse_polynomial_expression


class CurriculumDisposition(StrEnum):
    TOO_EASY = "too_easy"
    ACCEPTED = "accepted"
    DEFERRED = "deferred"
    INVALID = "invalid"
    DUPLICATE = "duplicate"


@dataclass(frozen=True, slots=True)
class CurriculumBand:
    min_resolved_iterations: int = 4
    max_resolved_iterations: int = 64
    min_dead_branches: int = 0
    max_nodes: int = 10_000

    def __post_init__(self) -> None:
        if self.min_resolved_iterations < 1:
            raise ValueError("min_resolved_iterations must be >= 1")
        if self.max_resolved_iterations < self.min_resolved_iterations:
            raise ValueError("max_resolved_iterations must be >= min_resolved_iterations")


@dataclass(frozen=True, slots=True)
class CurriculumProblem:
    id: str
    statement: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class CurriculumItem:
    problem: CurriculumProblem
    disposition: CurriculumDisposition
    outcome: SearchOutcome
    iterations: int
    node_count: int
    edge_count: int
    dead_branches: int
    novelty_score: float
    reason: str
    trace: list[dict[str, object]] = field(default_factory=list)


class CurriculumProblemGenerator(Protocol):
    def generate(self) -> CurriculumProblem: ...


class DivisibilityCurriculumGenerator:
    """Generate reproducible polynomial divisibility claims with known provenance.

    True tasks are constructed from products of consecutive integers. A configurable
    fraction is perturbed to create false claims; the solver must still find and validate
    the witness rather than trusting the generator label.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        false_fraction: float = 0.25,
        max_consecutive: int = 7,
    ) -> None:
        if not 0.0 <= false_fraction <= 1.0:
            raise ValueError("false_fraction must be in [0, 1]")
        self._rng = random.Random(seed)
        self.false_fraction = false_fraction
        self.max_consecutive = max(2, max_consecutive)
        self._counter = 0

    def generate(self) -> CurriculumProblem:
        self._counter += 1
        width = self._rng.randint(2, self.max_consecutive)
        start = self._rng.randint(-2, 2)
        n = sp.Symbol("n")
        expression = sp.Integer(1)
        for offset in range(start, start + width):
            expression *= n + offset
        expression = sp.expand(expression)
        factorial = math_factorial(width)
        divisors = [d for d in range(2, factorial + 1) if factorial % d == 0]
        modulus = self._rng.choice(divisors)
        expected_true = self._rng.random() >= self.false_fraction
        if not expected_true:
            expression = sp.expand(expression + self._rng.choice([1, 2, -1]))
        statement = f"{sp.sstr(expression)} is divisible by {modulus} for every integer n"
        digest = hashlib.sha256(statement.encode("utf-8")).hexdigest()[:16]
        return CurriculumProblem(
            id=f"CUR-{self._counter:06d}-{digest}",
            statement=statement,
            metadata={
                "generator": "consecutive_integer_product",
                "width": width,
                "start": start,
                "modulus": modulus,
                "construction_expected_true": expected_true,
            },
        )


class IncrementalResidueEnvironment:
    """One-residue-per-depth environment used to measure curriculum difficulty."""

    def __init__(self, statement: str, *, max_modulus: int = 256) -> None:
        parsed = ClaimParser().parse(statement)
        if parsed.kind != ClaimKind.DIVISIBILITY or parsed.expression is None or parsed.modulus is None:
            raise ValueError("Incremental curriculum environment supports divisibility claims only.")
        modulus = abs(parsed.modulus)
        if modulus < 1 or modulus > max_modulus:
            raise ValueError("Unsupported curriculum modulus.")
        variable = parsed.variables[0]
        self.expression = parse_polynomial_expression(parsed.expression, {variable})
        self.symbol = sp.Symbol(variable)
        self.variable = variable
        self.modulus = modulus

    def initial_state(self) -> ProofState:
        return self._state(0, depth=0)

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        checked = int(state.metadata["checked"])
        if checked >= self.modulus:
            return []
        return [
            ActionProposal(
                key=f"check_residue:{checked}",
                label=f"Check residue {checked} modulo {self.modulus}",
                prior=1.0,
            )
        ]

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        residue = int(action.key.split(":", 1)[1])
        expected = int(state.metadata["checked"])
        if residue != expected:
            raise ValueError("Residues must be checked in canonical order.")
        value = int(self.expression.subs(self.symbol, residue))
        remainder = value % self.modulus
        evidence = {"residue": residue, "value": value, "remainder": remainder}
        if remainder != 0:
            certificate = {
                "method": "incremental_residue_counterexample",
                "counterexample": {
                    self.variable: residue,
                    "value": value,
                    f"remainder_mod_{self.modulus}": remainder,
                },
                "counterexample_validated": True,
                "residue_evidence": [evidence],
            }
            return TransitionResult(
                state=self._state(residue + 1, depth=state.depth + 1),
                outcome=SearchOutcome.REFUTED,
                reward=1.0,
                verified=True,
                reason="A residue counterexample was validated.",
                certificate=certificate,
            )
        checked = residue + 1
        if checked == self.modulus:
            certificate = {
                "method": "complete_residue_exhaustion",
                "expression": sp.sstr(self.expression),
                "variable": self.variable,
                "modulus": self.modulus,
                "checked_residue_count": self.modulus,
            }
            return TransitionResult(
                state=self._state(checked, depth=state.depth + 1),
                outcome=SearchOutcome.PROVED,
                reward=1.0,
                verified=True,
                reason="Every residue class was checked.",
                certificate=certificate,
            )
        return TransitionResult(
            state=self._state(checked, depth=state.depth + 1),
            outcome=SearchOutcome.OPEN,
            reward=0.0,
            verified=True,
            reason=f"Residue {residue} satisfies the claim.",
            certificate={"residue_evidence": [evidence]},
        )

    def evaluate(self, state: ProofState) -> float:
        checked = int(state.metadata["checked"])
        return min(0.5, checked / max(1, self.modulus) * 0.5)

    def _state(self, checked: int, *, depth: int) -> ProofState:
        return ProofState(
            key=json.dumps(
                {
                    "kind": "incremental_residue",
                    "expression": sp.sstr(self.expression),
                    "modulus": self.modulus,
                    "checked": checked,
                },
                sort_keys=True,
            ),
            description=(
                f"Checked {checked}/{self.modulus} residues for divisibility of "
                f"{sp.sstr(self.expression)} by {self.modulus}."
            ),
            depth=depth,
            metadata={"checked": checked},
        )


class ReflectiveCurriculum:
    """Generate once, solve once at the hard budget, and retain the learning frontier.

    The original sketch solved every task twice (budget 100, then 1000). One bounded run
    already reveals the first verified resolution iteration, so this implementation avoids
    duplicate work and classifies by the observed trace.
    """

    def __init__(
        self,
        *,
        generator: CurriculumProblemGenerator,
        solver: Callable[[CurriculumProblem], SearchResult],
        band: CurriculumBand | None = None,
    ) -> None:
        self.generator = generator
        self.solver = solver
        self.band = band or CurriculumBand()
        self._seen: set[str] = set()
        self._token_document_frequency: dict[str, int] = {}
        self._accepted_count = 0

    def generate_episode(self) -> CurriculumItem:
        problem = self.generator.generate()
        fingerprint = _problem_fingerprint(problem.statement)
        if fingerprint in self._seen:
            return CurriculumItem(
                problem=problem,
                disposition=CurriculumDisposition.DUPLICATE,
                outcome=SearchOutcome.UNSUPPORTED,
                iterations=0,
                node_count=0,
                edge_count=0,
                dead_branches=0,
                novelty_score=0.0,
                reason="Canonical problem fingerprint was already seen.",
            )
        self._seen.add(fingerprint)
        novelty = self._novelty(problem.statement)
        try:
            result = self.solver(problem)
        except Exception as exc:
            return CurriculumItem(
                problem=problem,
                disposition=CurriculumDisposition.INVALID,
                outcome=SearchOutcome.ERROR,
                iterations=0,
                node_count=0,
                edge_count=0,
                dead_branches=0,
                novelty_score=novelty,
                reason=f"Solver failed: {type(exc).__name__}: {exc}",
            )
        dead_branches = sum(
            1 for node in result.dag.nodes.values() if node.terminal_outcome == SearchOutcome.DEAD_END
        )
        resolved = result.outcome in {SearchOutcome.PROVED, SearchOutcome.REFUTED}
        if not resolved:
            disposition = CurriculumDisposition.DEFERRED
            reason = "The hard search budget did not produce a verified resolution."
        elif result.iterations < self.band.min_resolved_iterations:
            disposition = CurriculumDisposition.TOO_EASY
            reason = "The task resolved below the curriculum's lower difficulty bound."
        elif (
            result.iterations <= self.band.max_resolved_iterations
            and dead_branches >= self.band.min_dead_branches
            and len(result.dag.nodes) <= self.band.max_nodes
        ):
            disposition = CurriculumDisposition.ACCEPTED
            reason = "The task lies inside the verified learning-frontier band."
            self._accepted_count += 1
        else:
            disposition = CurriculumDisposition.DEFERRED
            reason = "The task resolved outside the current learning-frontier band."
        self._update_novelty_statistics(problem.statement)
        return CurriculumItem(
            problem=problem,
            disposition=disposition,
            outcome=result.outcome,
            iterations=result.iterations,
            node_count=len(result.dag.nodes),
            edge_count=len(result.dag.edges),
            dead_branches=dead_branches,
            novelty_score=novelty,
            reason=reason,
            trace=_trace_rows(problem.id, result),
        )

    def run(self, episodes: int) -> list[CurriculumItem]:
        if episodes < 1:
            raise ValueError("episodes must be >= 1")
        return [self.generate_episode() for _ in range(episodes)]

    def _novelty(self, statement: str) -> float:
        tokens = set(statement.casefold().split())
        if not tokens or not self._token_document_frequency:
            return 1.0
        commonness = sum(self._token_document_frequency.get(token, 0) for token in tokens)
        denominator = max(1, len(tokens) * max(1, len(self._seen) - 1))
        return max(0.0, min(1.0, 1.0 - commonness / denominator))

    def _update_novelty_statistics(self, statement: str) -> None:
        for token in set(statement.casefold().split()):
            self._token_document_frequency[token] = self._token_document_frequency.get(token, 0) + 1


def build_incremental_solver(
    *,
    max_iterations: int = 512,
    timeout_seconds: float = 10.0,
    max_modulus: int = 256,
) -> Callable[[CurriculumProblem], SearchResult]:
    def solve(problem: CurriculumProblem) -> SearchResult:
        environment = IncrementalResidueEnvironment(problem.statement, max_modulus=max_modulus)
        limits = SearchLimits(
            max_iterations=max_iterations,
            max_depth=max_iterations,
            max_nodes=max_iterations + 2,
            max_edges=max_iterations + 2,
            timeout_seconds=timeout_seconds,
            max_actions_per_node=1,
        )
        return ProofMCTS(environment, limits).search()

    return solve


def write_curriculum_jsonl(items: Iterable[CurriculumItem], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(
                json.dumps(
                    {
                        "problem": {
                            "id": item.problem.id,
                            "statement": item.problem.statement,
                            "metadata": item.problem.metadata,
                        },
                        "disposition": item.disposition.value,
                        "outcome": item.outcome.value,
                        "iterations": item.iterations,
                        "node_count": item.node_count,
                        "edge_count": item.edge_count,
                        "dead_branches": item.dead_branches,
                        "novelty_score": item.novelty_score,
                        "reason": item.reason,
                        "trace": item.trace,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    return target


def _trace_rows(episode_id: str, result: SearchResult) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    path = result.best_path
    for index, edge in enumerate(path):
        terminal = index == len(path) - 1 and result.outcome in {
            SearchOutcome.PROVED,
            SearchOutcome.REFUTED,
        }
        rows.append(
            {
                "episode_id": episode_id,
                "index": index,
                "state": result.dag.nodes[edge.source_id].state.description,
                "action": edge.action.key,
                "legal_actions": [
                    result.dag.edges[edge_id].action.key
                    for edge_id in result.dag.nodes[edge.source_id].outgoing_edge_ids
                ],
                "next_state": result.dag.nodes[edge.target_id].state.description,
                "reward": 1.0 if terminal else 0.0,
                "terminal": terminal,
                "verified": edge.verified,
                "outcome": edge.outcome.value,
            }
        )
    return rows


def _problem_fingerprint(statement: str) -> str:
    normalized = " ".join(statement.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def math_factorial(value: int) -> int:
    result = 1
    for item in range(2, value + 1):
        result *= item
    return result
