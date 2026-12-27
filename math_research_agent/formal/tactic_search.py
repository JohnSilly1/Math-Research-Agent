from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from math_research_agent.core.schemas import (
    FormalProofCandidate,
    LeanCheckResult,
    LeanTranslation,
)
from math_research_agent.formal.checker import LeanCLIProofChecker, LeanProofChecker
from math_research_agent.formal.translator import Lean4Translator
from math_research_agent.audit.hash_chain import AuditLogger
from math_research_agent.learning.lean_critic import LeanCriticGate
from math_research_agent.proof_search.engine import ProofMCTS, SearchResult
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchLimits,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.research.claim_parser import ClaimParser, ParsedClaim


@dataclass(frozen=True, slots=True)
class LeanTacticObservation:
    valid: bool
    solved: bool
    goals: tuple[str, ...]
    exact_check: LeanCheckResult
    prefix_check: LeanCheckResult | None
    exact_source: str
    diagnostic_source: str | None
    reason: str


class LeanTacticDriver(Protocol):
    def inspect(
        self,
        translation: LeanTranslation,
        tactics: Sequence[str],
        *,
        timeout_seconds: float,
    ) -> LeanTacticObservation: ...


class LeanTacticGenerator(Protocol):
    def propose(self, state: ProofState) -> Sequence[ActionProposal]: ...


class LeanCLITacticDriver:
    """Apply tactics through real Lean using a sound terminal gate.

    For an intermediate prefix the driver compiles a diagnostic source containing
    ``trace_state`` and explicit ``sorry`` placeholders. Acceptance of that diagnostic source
    means only that the tactic prefix is syntactically and elaborationally valid. A branch is
    PROVED exclusively when the exact source, with no placeholder, is accepted by Lean.
    """

    def __init__(self, checker: LeanProofChecker) -> None:
        self.checker = checker

    def inspect(
        self,
        translation: LeanTranslation,
        tactics: Sequence[str],
        *,
        timeout_seconds: float,
    ) -> LeanTacticObservation:
        clean = tuple(_validate_tactic_fragment(item) for item in tactics)
        exact_source = assemble_lean_source(translation, clean)
        exact = self.checker.check(exact_source, timeout_seconds=timeout_seconds)
        if exact.accepted:
            return LeanTacticObservation(
                valid=True,
                solved=True,
                goals=(),
                exact_check=exact,
                prefix_check=None,
                exact_source=exact_source,
                diagnostic_source=None,
                reason="Lean accepted the exact tactic sequence without placeholders.",
            )
        if exact.return_code is None and "unavailable" in exact.stderr.casefold():
            return LeanTacticObservation(
                valid=False,
                solved=False,
                goals=(),
                exact_check=exact,
                prefix_check=None,
                exact_source=exact_source,
                diagnostic_source=None,
                reason="Lean environment is unavailable.",
            )

        diagnostic_source = assemble_lean_source(
            translation,
            [*clean, "trace_state", "all_goals sorry"],
        )
        diagnostic = self.checker.check(diagnostic_source, timeout_seconds=timeout_seconds)
        if not diagnostic.accepted:
            return LeanTacticObservation(
                valid=False,
                solved=False,
                goals=(),
                exact_check=exact,
                prefix_check=diagnostic,
                exact_source=exact_source,
                diagnostic_source=diagnostic_source,
                reason="Lean rejected the tactic prefix even with explicit diagnostic placeholders.",
            )
        goals = tuple(_parse_lean_goals(f"{diagnostic.stdout}\n{diagnostic.stderr}"))
        if not goals:
            goals = ("Lean accepted the prefix; goal text was not recoverable from diagnostics.",)
        return LeanTacticObservation(
            valid=True,
            solved=False,
            goals=goals,
            exact_check=exact,
            prefix_check=diagnostic,
            exact_source=exact_source,
            diagnostic_source=diagnostic_source,
            reason="Lean accepted the tactic prefix; unresolved goals remain.",
        )


class StaticLeanTacticGenerator:
    def __init__(self, tactics: Sequence[str] | None = None) -> None:
        candidates = tactics or (
            "simp",
            "norm_num",
            "ring",
            "ring_nf",
            "omega",
            "linarith",
            "nlinarith",
            "aesop",
            "decide",
        )
        self.tactics = tuple(dict.fromkeys(_validate_tactic_fragment(item) for item in candidates))

    def propose(self, state: ProofState) -> list[ActionProposal]:
        existing = set(str(item) for item in state.metadata.get("tactics", []))
        return [
            ActionProposal(
                key=f"lean_tactic:{hashlib.sha256(tactic.encode('utf-8')).hexdigest()[:12]}",
                label=tactic,
                prior=(0.75 if tactic in {"simp", "norm_num", "omega", "ring"} else 0.35),
                metadata={"tactic": tactic, "edge_type": "lean_tactic"},
            )
            for tactic in self.tactics
            if tactic not in existing or tactic in {"simp", "aesop"}
        ]


class PersonalMathlibTacticGenerator:
    """Expose Lean-accepted personal lemmas as ``exact``/``apply`` tactics."""

    def __init__(self, library: PersonalMathlib, *, limit: int = 32) -> None:
        self.library = library
        self.limit = max(1, limit)

    def propose(self, state: ProofState) -> list[ActionProposal]:
        actions: list[ActionProposal] = []
        for lemma in self.library.list_lemmas(limit=self.limit):
            if not lemma.lean_name or not lemma.lean_source:
                continue
            usage = self.library.lemma_usage_stats(lemma.key)
            for tactic in (f"exact {lemma.lean_name}", f"apply {lemma.lean_name}"):
                actions.append(
                    ActionProposal(
                        key=(
                            "lean_lemma:"
                            f"{lemma.key}:{hashlib.sha256(tactic.encode('utf-8')).hexdigest()[:10]}"
                        ),
                        label=tactic,
                        prior=0.55 + 0.35 * usage.success_rate,
                        metadata={
                            "tactic": tactic,
                            "edge_type": "lemma_invocation",
                            "lemma_key": lemma.key,
                            "lean_name": lemma.lean_name,
                        },
                    )
                )
        return actions


class CompositeLeanTacticGenerator:
    def __init__(self, *generators: LeanTacticGenerator) -> None:
        self.generators = generators

    def propose(self, state: ProofState) -> list[ActionProposal]:
        proposals: dict[str, ActionProposal] = {}
        for generator in self.generators:
            for proposal in generator.propose(state):
                proposals.setdefault(proposal.key, proposal)
        return list(proposals.values())


class CriticGuidedTacticGenerator:
    """Downweight likely Lean failures while preserving an exploration escape hatch."""

    def __init__(
        self,
        base: LeanTacticGenerator,
        gate: LeanCriticGate,
        *,
        retain_deferred: int = 1,
    ) -> None:
        self.base = base
        self.gate = gate
        self.retain_deferred = max(1, retain_deferred)

    def propose(self, state: ProofState) -> list[ActionProposal]:
        proposals = list(self.base.propose(state))
        adjusted: list[tuple[bool, float, ActionProposal]] = []
        for proposal in proposals:
            tactic = str(proposal.metadata.get("tactic", proposal.label))
            risk = self.gate.risk(state.description, tactic)
            defer = self.gate.should_defer(state.description, tactic)
            adjusted.append(
                (
                    defer,
                    risk,
                    ActionProposal(
                        key=proposal.key,
                        label=proposal.label,
                        prior=self.gate.adjusted_prior(
                            state.description,
                            tactic,
                            proposal.prior,
                        ),
                        metadata={**proposal.metadata, "lean_critic_risk": risk, "deferred": defer},
                    ),
                )
            )
        retained = [proposal for deferred, _, proposal in adjusted if not deferred]
        if len(retained) < self.retain_deferred:
            deferred = sorted(
                ((risk, proposal) for is_deferred, risk, proposal in adjusted if is_deferred),
                key=lambda item: (item[0], item[1].key),
            )
            retained.extend(proposal for _, proposal in deferred[: self.retain_deferred - len(retained)])
        return retained


class LeanProofSearchEnvironment:
    """Generic PUCT environment over real Lean tactic prefixes."""

    def __init__(
        self,
        translation: LeanTranslation,
        *,
        driver: LeanTacticDriver,
        generator: LeanTacticGenerator,
        per_tactic_timeout_seconds: float = 30.0,
        max_tactics: int = 24,
        personal_mathlib: PersonalMathlib | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        if per_tactic_timeout_seconds <= 0 or max_tactics < 1:
            raise ValueError("Invalid Lean tactic-search limits.")
        self.translation = translation
        self.driver = driver
        self.generator = generator
        self.per_tactic_timeout_seconds = per_tactic_timeout_seconds
        self.max_tactics = max_tactics
        self.personal_mathlib = personal_mathlib
        self.audit_logger = audit_logger

    def initial_state(self) -> ProofState:
        return self._state((), (self.translation.theorem_statement,), depth=0)

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        tactics = tuple(str(item) for item in state.metadata.get("tactics", []))
        if len(tactics) >= self.max_tactics:
            return []
        return list(self.generator.propose(state))

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        tactic = _validate_tactic_fragment(str(action.metadata.get("tactic", action.label)))
        tactics = tuple(str(item) for item in state.metadata.get("tactics", [])) + (tactic,)
        observation = self.driver.inspect(
            self.translation,
            tactics,
            timeout_seconds=self.per_tactic_timeout_seconds,
        )
        if self.audit_logger is not None:
            checker = observation.exact_check
            self.audit_logger.append(
                "lean_tactic_attempt",
                {
                    "state": state.description,
                    "state_key": state.key,
                    "tactic": tactic,
                    "tactic_sequence": list(tactics),
                    "accepted": observation.solved,
                    "prefix_valid": observation.valid,
                    "solved": observation.solved,
                    "goals": list(observation.goals),
                    "return_code": checker.return_code,
                    "stderr": checker.stderr[-8000:],
                    "checker_name": checker.checker_name,
                    "source_sha256": checker.source_sha256,
                    "reason": observation.reason,
                },
            )
        lemma_key = str(action.metadata.get("lemma_key", ""))
        if lemma_key and self.personal_mathlib is not None:
            self.personal_mathlib.record_lemma_usage(
                lemma_key,
                success=observation.valid,
                state_key=state.key,
                reason=observation.reason,
            )
        if observation.solved:
            certificate = {
                "method": "lean_kernel_tactic_sequence",
                "translation": self.translation.model_dump(mode="json"),
                "tactics": list(tactics),
                "assembled_lean_source": observation.exact_source,
                "lean_checker": observation.exact_check.model_dump(mode="json"),
                "placeholder_free": True,
            }
            return TransitionResult(
                state=self._state(tactics, (), depth=state.depth + 1, certificate=certificate),
                outcome=SearchOutcome.PROVED,
                reward=1.0,
                verified=True,
                reason=observation.reason,
                certificate=certificate,
            )
        if not observation.valid:
            certificate = {
                "method": "lean_rejected_tactic_prefix",
                "tactics": list(tactics),
                "exact_check": observation.exact_check.model_dump(mode="json"),
                "prefix_check": (
                    observation.prefix_check.model_dump(mode="json")
                    if observation.prefix_check is not None
                    else None
                ),
            }
            return TransitionResult(
                state=self._state(
                    tactics,
                    ("Lean rejected this tactic prefix.",),
                    depth=state.depth + 1,
                    certificate=certificate,
                ),
                outcome=SearchOutcome.DEAD_END,
                reward=-1.0,
                verified=True,
                reason=observation.reason,
                certificate=certificate,
            )
        certificate = {
            "method": "lean_verified_tactic_prefix",
            "tactics": list(tactics),
            "goals": list(observation.goals),
            "diagnostic_source_sha256": (
                hashlib.sha256((observation.diagnostic_source or "").encode("utf-8")).hexdigest()
            ),
            "placeholder_free": False,
        }
        return TransitionResult(
            state=self._state(
                tactics,
                observation.goals,
                depth=state.depth + 1,
                certificate=certificate,
            ),
            outcome=SearchOutcome.OPEN,
            reward=0.05,
            verified=True,
            reason=observation.reason,
            certificate=certificate,
        )

    def evaluate(self, state: ProofState) -> float:
        goals = tuple(str(item) for item in state.metadata.get("goals", []))
        tactics = tuple(str(item) for item in state.metadata.get("tactics", []))
        if not goals:
            return 1.0
        goal_penalty = min(0.8, 0.12 * len(goals))
        depth_penalty = min(0.3, 0.015 * len(tactics))
        return max(-0.8, 0.35 - goal_penalty - depth_penalty)

    def _state(
        self,
        tactics: Sequence[str],
        goals: Sequence[str],
        *,
        depth: int,
        certificate: dict[str, Any] | None = None,
    ) -> ProofState:
        payload = "\0".join([self.translation.theorem_statement, *tactics, *goals])
        key = f"lean:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
        description = (
            f"Lean theorem: {self.translation.theorem_statement}\n"
            f"Tactics: {list(tactics)}\n"
            f"Goals: {list(goals)}"
        )
        return ProofState(
            key=key,
            description=description,
            depth=depth,
            metadata={
                "tactics": list(tactics),
                "goals": list(goals),
                "theorem_statement": self.translation.theorem_statement,
                "certificate": certificate or {},
            },
        )


@dataclass(slots=True)
class LeanBatchProofSearchService:
    checker: LeanProofChecker
    limits: SearchLimits = field(default_factory=lambda: SearchLimits(max_iterations=128, timeout_seconds=120.0))
    driver: LeanTacticDriver | None = None
    tactic_generator: LeanTacticGenerator = field(default_factory=StaticLeanTacticGenerator)
    per_tactic_timeout_seconds: float = 30.0
    personal_mathlib: PersonalMathlib | None = None
    audit_logger: AuditLogger | None = None

    def solve_claim(self, claim: str) -> SearchResult:
        parsed = ClaimParser().parse(claim)
        translation = Lean4Translator().translate(parsed)
        generator: LeanTacticGenerator = self.tactic_generator
        if self.personal_mathlib is not None:
            generator = CompositeLeanTacticGenerator(
                PersonalMathlibTacticGenerator(self.personal_mathlib),
                generator,
            )
        environment = LeanProofSearchEnvironment(
            translation,
            driver=(self.driver or LeanCLITacticDriver(self.checker)),
            generator=generator,
            per_tactic_timeout_seconds=self.per_tactic_timeout_seconds,
            personal_mathlib=self.personal_mathlib,
            audit_logger=self.audit_logger,
        )
        return ProofMCTS(environment, self.limits).search()


class LeanTacticSearchFormalProver:
    """Use real Lean tactic-state search as a FormalProver candidate generator.

    The resulting proof term is checked again by ``FormalProofTool``. This deliberate double
    gate lets the search use diagnostic placeholder sources internally while ensuring the final
    candidate is accepted as an exact theorem source by the existing formal pipeline.
    """

    name = "lean-tactic-search-prover"

    def __init__(
        self,
        checker: LeanProofChecker,
        *,
        limits: SearchLimits | None = None,
        tactic_generator: LeanTacticGenerator | None = None,
        per_tactic_timeout_seconds: float = 30.0,
        personal_mathlib: PersonalMathlib | None = None,
        audit_logger: AuditLogger | None = None,
        driver: LeanTacticDriver | None = None,
    ) -> None:
        self.checker = checker
        self.limits = limits or SearchLimits(max_iterations=128, timeout_seconds=120.0)
        self.tactic_generator = tactic_generator or StaticLeanTacticGenerator()
        self.per_tactic_timeout_seconds = per_tactic_timeout_seconds
        self.personal_mathlib = personal_mathlib
        self.audit_logger = audit_logger
        self.driver = driver

    def propose_proof(
        self,
        claim: ParsedClaim,
        translation: LeanTranslation,
        *,
        timeout_seconds: float,
    ) -> FormalProofCandidate:
        del claim
        limits = SearchLimits(
            max_iterations=self.limits.max_iterations,
            max_nodes=self.limits.max_nodes,
            max_edges=self.limits.max_edges,
            max_depth=self.limits.max_depth,
            timeout_seconds=min(timeout_seconds, self.limits.timeout_seconds),
            max_actions_per_node=self.limits.max_actions_per_node,
            c_puct=self.limits.c_puct,
            discount=self.limits.discount,
            random_seed=self.limits.random_seed,
        )
        generator: LeanTacticGenerator = self.tactic_generator
        if self.personal_mathlib is not None:
            generator = CompositeLeanTacticGenerator(
                PersonalMathlibTacticGenerator(self.personal_mathlib),
                generator,
            )
        environment = LeanProofSearchEnvironment(
            translation,
            driver=(self.driver or LeanCLITacticDriver(self.checker)),
            generator=generator,
            per_tactic_timeout_seconds=min(
                self.per_tactic_timeout_seconds,
                timeout_seconds,
            ),
            personal_mathlib=self.personal_mathlib,
            audit_logger=self.audit_logger,
        )
        result = ProofMCTS(environment, limits).search()
        if result.outcome != SearchOutcome.PROVED or not result.best_path:
            raise RuntimeError(
                f"Lean tactic search ended with {result.outcome.value}: {result.reason}"
            )
        tactics = [str(edge.action.metadata.get("tactic", edge.action.label)) for edge in result.best_path]
        proof_term = "by\n" + "\n".join(f"  {tactic}" for tactic in tactics)
        digest = hashlib.sha256(proof_term.encode("utf-8")).hexdigest()
        return FormalProofCandidate(
            proof_term=proof_term,
            provider_name=self.name,
            model_name="real-lean-puct",
            raw_response_digest=digest,
            metadata={
                "candidate_only": True,
                "lean_gatekeeper_required": True,
                "search_outcome": result.outcome.value,
                "search_iterations": result.iterations,
                "search_nodes": len(result.dag.nodes),
                "search_edges": len(result.dag.edges),
                "selected_tactics": tactics,
            },
        )


def assemble_lean_source(
    translation: LeanTranslation,
    tactics: Sequence[str],
) -> str:
    imports = "\n".join(f"import {item}" for item in translation.imports)
    body = "\n".join(f"  {item}" for item in tactics)
    if not body:
        body = "  skip"
    return f"{imports}\n\n{translation.theorem_statement} := by\n{body}\n"


def _validate_tactic_fragment(value: str) -> str:
    tactic = value.strip()
    if not tactic or len(tactic) > 500:
        raise ValueError("Lean tactic must contain between 1 and 500 characters.")
    if "\n" in tactic or "\r" in tactic:
        raise ValueError("Lean tactic actions must be single-line fragments.")
    banned = re.compile(
        r"\b(sorry|admit|axiom|theorem|opaque|unsafe|import|namespace|section|end)\b|#",
        flags=re.IGNORECASE,
    )
    if banned.search(tactic):
        raise ValueError("Unsafe or proof-bypassing Lean fragment was rejected.")
    return tactic


def _parse_lean_goals(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").splitlines()
    goals: list[str] = []
    current: list[str] = []
    for raw in lines:
        line = raw.strip()
        if "⊢" in line:
            if current:
                goals.append(" ".join(current).strip())
            current = [line[line.index("⊢") :].strip()]
        elif current and line and not re.match(r"^(info|warning|error):", line.casefold()):
            if line.startswith(("case ", "this :", "h ", "⊢")):
                current.append(line)
        elif current and not line:
            goals.append(" ".join(current).strip())
            current = []
    if current:
        goals.append(" ".join(current).strip())
    return list(dict.fromkeys(goal for goal in goals if goal))
