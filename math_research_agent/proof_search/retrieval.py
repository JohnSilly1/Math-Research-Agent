from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from math_research_agent.core.schemas import VerificationLevel
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.proof_search.personal_mathlib import (
    PersonalLemma,
    PersonalMathlib,
    validate_symbolic_certificate,
)
from math_research_agent.proof_search.protocols import ProofSearchEnvironment
from math_research_agent.research.claim_parser import (
    ClaimKind,
    ClaimParser,
    ParsedClaim,
    parse_polynomial_expression,
)


@dataclass(frozen=True, slots=True)
class LemmaBinding:
    substitutions: dict[str, str] = field(default_factory=dict)
    exact_target: bool = False


@dataclass(frozen=True, slots=True)
class PreparedLemmaInvocation:
    lemma_key: str
    statement: str
    score: float
    binding: LemmaBinding
    certificate: dict[str, Any]
    verification_level: VerificationLevel

    @property
    def action_key(self) -> str:
        payload = "\0".join(
            [self.lemma_key, *[f"{key}={value}" for key, value in sorted(self.binding.substitutions.items())]]
        )
        suffix = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        return f"invoke_lemma:{self.lemma_key}:{suffix}"


class LemmaRetriever:
    """Retrieve and deterministically unify PersonalMathlib lemmas with a proof state.

    Text similarity is only a candidate generator. An action is exposed to PUCT only after a
    structural matcher can construct a fresh certificate for the current target. This prevents
    a semantically unrelated high-cosine lemma from becoming an executable proof action.
    """

    def __init__(
        self,
        library: PersonalMathlib,
        *,
        top_k: int = 4,
        minimum_score: float = 0.10,
        candidate_pool: int = 256,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not 0.0 <= minimum_score <= 1.0:
            raise ValueError("minimum_score must be in [0, 1]")
        self.library = library
        self.top_k = top_k
        self.minimum_score = minimum_score
        self.candidate_pool = max(top_k, candidate_pool)

    def retrieve(self, state: ProofState) -> list[PreparedLemmaInvocation]:
        target = _state_as_claim(state)
        if target is None:
            return []
        state_terms = _term_vector(state.description)
        prepared: list[PreparedLemmaInvocation] = []
        for lemma in self.library.list_lemmas(limit=self.candidate_pool):
            invocation = self._prepare(target, state, lemma, state_terms)
            if invocation is not None and invocation.score >= self.minimum_score:
                prepared.append(invocation)
        return sorted(
            prepared,
            key=lambda item: (-item.score, -int(item.verification_level), item.lemma_key),
        )[: self.top_k]

    def prepare_by_key(self, state: ProofState, lemma_key: str) -> PreparedLemmaInvocation | None:
        lemma = self.library.get(lemma_key)
        target = _state_as_claim(state)
        if lemma is None or target is None:
            return None
        return self._prepare(target, state, lemma, _term_vector(state.description))

    def _prepare(
        self,
        target: ParsedClaim,
        state: ProofState,
        lemma: PersonalLemma,
        state_terms: Counter[str],
    ) -> PreparedLemmaInvocation | None:
        parsed_lemma = ClaimParser().parse(lemma.statement)
        matched = _unify_and_recertify(target, parsed_lemma, lemma)
        if matched is None:
            return None
        binding, certificate = matched
        if not validate_symbolic_certificate(certificate):
            return None
        lexical = _cosine(state_terms, _term_vector(lemma.statement))
        usage = self.library.lemma_usage_stats(lemma.key)
        level_bonus = 0.08 if lemma.verification_level == VerificationLevel.FORMAL else 0.04
        exact_bonus = 0.60 if binding.exact_target else 0.25
        reliability_bonus = 0.08 * usage.success_rate
        score = min(1.0, exact_bonus + 0.25 * lexical + level_bonus + reliability_bonus)
        return PreparedLemmaInvocation(
            lemma_key=lemma.key,
            statement=lemma.statement,
            score=score,
            binding=binding,
            certificate=certificate,
            verification_level=lemma.verification_level,
        )


class LemmaActionEnvironment:
    """Add verified PersonalMathlib invocations to an existing action space."""

    def __init__(
        self,
        base: ProofSearchEnvironment,
        retriever: LemmaRetriever,
        *,
        lemma_prior_scale: float = 1.0,
    ) -> None:
        if lemma_prior_scale <= 0:
            raise ValueError("lemma_prior_scale must be > 0")
        self.base = base
        self.retriever = retriever
        self.lemma_prior_scale = lemma_prior_scale

    def initial_state(self) -> ProofState:
        return self.base.initial_state()

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        primitive = list(self.base.legal_actions(state))
        lemma_actions: list[ActionProposal] = []
        for invocation in self.retriever.retrieve(state):
            lemma_actions.append(
                ActionProposal(
                    key=invocation.action_key,
                    label=f"Invoke verified lemma: {invocation.statement}",
                    prior=max(1e-6, invocation.score * self.lemma_prior_scale),
                    metadata={
                        "edge_type": "lemma_invocation",
                        "lemma_key": invocation.lemma_key,
                        "lemma_statement": invocation.statement,
                        "binding": dict(invocation.binding.substitutions),
                        "retrieval_score": invocation.score,
                        "verification_level": int(invocation.verification_level),
                    },
                )
            )
        # Retrieved, already-admitted lemmas are placed before primitive tactics so a direct
        # theorem reuse can resolve the node without rebuilding the old proof. PUCT still
        # receives primitive alternatives and may explore them when retrieval is inapplicable.
        return [*lemma_actions, *primitive]

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        if not action.key.startswith("invoke_lemma:"):
            return self.base.transition(state, action)
        lemma_key = str(action.metadata.get("lemma_key", ""))
        invocation = self.retriever.prepare_by_key(state, lemma_key)
        if invocation is None or action.key != invocation.action_key:
            self.retriever.library.record_lemma_usage(
                lemma_key,
                success=False,
                state_key=state.key,
                reason="Invocation failed deterministic re-unification.",
            )
            return TransitionResult(
                state=ProofState(
                    key=f"invalid-lemma-action:{state.key}:{lemma_key}",
                    description="The retrieved lemma does not unify with the current target.",
                    depth=state.depth + 1,
                    metadata={"lemma_key": lemma_key},
                ),
                outcome=SearchOutcome.DEAD_END,
                reward=-1.0,
                verified=True,
                reason="Retrieved lemma failed its structural applicability gate.",
                certificate={"lemma_key": lemma_key, "applicable": False},
            )
        certificate = {
            **invocation.certificate,
            "retrieved_lemma": {
                "lemma_key": invocation.lemma_key,
                "statement": invocation.statement,
                "binding": dict(invocation.binding.substitutions),
                "retrieval_score": invocation.score,
                "stored_verification_level": int(invocation.verification_level),
            },
        }
        # The mathematical core of the certificate was recomputed above; the retrieval
        # provenance is extra metadata and does not participate in admission.
        self.retriever.library.record_lemma_usage(
            invocation.lemma_key,
            success=True,
            state_key=state.key,
            reason="Deterministic unification and certificate replay succeeded.",
        )
        return TransitionResult(
            state=ProofState(
                key=f"proved-by-lemma:{state.key}:{invocation.lemma_key}",
                description=f"The target follows from PersonalMathlib lemma {invocation.lemma_key}.",
                depth=state.depth + 1,
                metadata={
                    "certificate": certificate,
                    "depends_on_lemmas": [invocation.lemma_key],
                    "lemma_key": invocation.lemma_key,
                },
            ),
            outcome=SearchOutcome.PROVED,
            reward=1.0,
            verified=True,
            reason="A stored verified lemma was structurally unified and its certificate replayed.",
            certificate=certificate,
        )

    def evaluate(self, state: ProofState) -> float:
        return self.base.evaluate(state)


def _state_as_claim(state: ProofState) -> ParsedClaim | None:
    metadata = state.metadata
    expression = metadata.get("expression")
    variable = metadata.get("variable")
    modulus = metadata.get("modulus") or metadata.get("target_modulus")
    if isinstance(expression, str) and isinstance(variable, str) and isinstance(modulus, int):
        return ClaimParser().parse(
            f"{expression} is divisible by {abs(modulus)} for every integer {variable}"
        )
    lhs = metadata.get("lhs")
    rhs = metadata.get("rhs")
    if isinstance(lhs, str) and isinstance(rhs, str):
        return ClaimParser().parse(f"{lhs} = {rhs}")
    parsed = ClaimParser().parse(state.description)
    return parsed if parsed.kind != ClaimKind.UNKNOWN else None


def _unify_and_recertify(
    target: ParsedClaim,
    stored: ParsedClaim,
    lemma: PersonalLemma,
) -> tuple[LemmaBinding, dict[str, Any]] | None:
    if target.kind != stored.kind:
        return None
    if target.kind == ClaimKind.DIVISIBILITY:
        return _unify_divisibility(target, stored, lemma)
    if target.kind == ClaimKind.POLYNOMIAL_EQUATION:
        return _unify_identity(target, stored, lemma)
    return None


def _unify_divisibility(
    target: ParsedClaim,
    stored: ParsedClaim,
    lemma: PersonalLemma,
) -> tuple[LemmaBinding, dict[str, Any]] | None:
    if (
        target.expression is None
        or stored.expression is None
        or target.modulus is None
        or stored.modulus is None
        or len(target.variables) != 1
        or len(stored.variables) != 1
        or abs(target.modulus) != abs(stored.modulus)
    ):
        return None
    target_var = target.variables[0]
    stored_var = stored.variables[0]
    target_expr = parse_polynomial_expression(target.expression, {target_var})
    stored_expr = parse_polynomial_expression(stored.expression, {stored_var})
    renamed = stored_expr.xreplace({sp.Symbol(stored_var): sp.Symbol(target_var)})
    if sp.expand(target_expr - renamed) != 0:
        return None
    modulus = abs(target.modulus)
    symbol = sp.Symbol(target_var)
    evidence = []
    for residue in range(modulus):
        value = int(target_expr.subs(symbol, residue))
        evidence.append({"residue": residue, "value": value, "remainder": value % modulus})
    certificate = {
        "method": "complete_residue_exhaustion",
        "modulus": modulus,
        "variable": target_var,
        "expression": sp.sstr(target_expr),
        "factorization": sp.sstr(sp.factor(target_expr)),
        "residue_evidence": evidence,
        "argument": "Replayed a complete residue certificate after exact polynomial unification.",
        "source_certificate_digest": _certificate_digest(lemma.certificate),
    }
    return (
        LemmaBinding(
            substitutions=({stored_var: target_var} if stored_var != target_var else {}),
            exact_target=True,
        ),
        certificate,
    )


def _unify_identity(
    target: ParsedClaim,
    stored: ParsedClaim,
    lemma: PersonalLemma,
) -> tuple[LemmaBinding, dict[str, Any]] | None:
    if (
        target.lhs is None
        or target.rhs is None
        or stored.lhs is None
        or stored.rhs is None
        or len(target.variables) != 1
        or len(stored.variables) != 1
    ):
        return None
    target_var = target.variables[0]
    stored_var = stored.variables[0]
    t_lhs = parse_polynomial_expression(target.lhs, {target_var})
    t_rhs = parse_polynomial_expression(target.rhs, {target_var})
    s_lhs = parse_polynomial_expression(stored.lhs, {stored_var}).xreplace(
        {sp.Symbol(stored_var): sp.Symbol(target_var)}
    )
    s_rhs = parse_polynomial_expression(stored.rhs, {stored_var}).xreplace(
        {sp.Symbol(stored_var): sp.Symbol(target_var)}
    )
    same_orientation = sp.expand((t_lhs - t_rhs) - (s_lhs - s_rhs)) == 0
    reverse_orientation = sp.expand((t_lhs - t_rhs) + (s_lhs - s_rhs)) == 0
    if not same_orientation and not reverse_orientation:
        return None
    if sp.expand(t_lhs - t_rhs) != 0:
        return None
    certificate = {
        "method": "polynomial_normal_form",
        "lhs": sp.sstr(t_lhs),
        "rhs": sp.sstr(t_rhs),
        "normalized_difference": "0",
        "source_certificate_digest": _certificate_digest(lemma.certificate),
    }
    return (
        LemmaBinding(
            substitutions=({stored_var: target_var} if stored_var != target_var else {}),
            exact_target=True,
        ),
        certificate,
    )


def _certificate_digest(certificate: dict[str, Any]) -> str:
    import json

    payload = json.dumps(certificate, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _term_vector(text: str) -> Counter[str]:
    tokens = re.findall(r"[a-z_]+|\d+|[+*^=()\-/]", text.casefold())
    vector = Counter(tokens)
    # Character trigrams retain useful signal across variable renaming and punctuation.
    compact = re.sub(r"\s+", "", text.casefold())
    vector.update(f"tri:{compact[index:index + 3]}" for index in range(max(0, len(compact) - 2)))
    return vector


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(key, 0) for key, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
