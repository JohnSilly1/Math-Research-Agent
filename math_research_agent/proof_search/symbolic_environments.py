from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import sympy as sp

from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.research.claim_parser import ParsedClaim, parse_polynomial_expression


class PolynomialIdentityEnvironment:
    """One-step deterministic environment for a univariate polynomial identity."""

    def __init__(self, parsed_claim: ParsedClaim) -> None:
        if parsed_claim.lhs is None or parsed_claim.rhs is None or len(parsed_claim.variables) != 1:
            raise ValueError("Polynomial identity search requires one variable and two sides.")
        variable = parsed_claim.variables[0]
        self._symbol = sp.Symbol(variable)
        self._lhs = parse_polynomial_expression(parsed_claim.lhs, {variable})
        self._rhs = parse_polynomial_expression(parsed_claim.rhs, {variable})
        self._variable = variable

    def initial_state(self) -> ProofState:
        return ProofState(
            key=json.dumps(
                {"kind": "polynomial_identity", "lhs": sp.sstr(self._lhs), "rhs": sp.sstr(self._rhs)},
                sort_keys=True,
            ),
            description=f"Prove the polynomial identity {self._lhs} = {self._rhs}.",
            metadata={"lhs": sp.sstr(self._lhs), "rhs": sp.sstr(self._rhs), "variable": self._variable},
        )

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        return [ActionProposal(key="normalize_difference", label="Normalize lhs - rhs", prior=1.0)]

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        if action.key != "normalize_difference":
            raise ValueError(f"Unsupported identity action {action.key!r}.")
        difference = sp.expand(self._lhs - self._rhs)
        if difference == 0:
            certificate = {
                "method": "polynomial_normal_form",
                "lhs": sp.sstr(self._lhs),
                "rhs": sp.sstr(self._rhs),
                "normalized_difference": "0",
            }
            return TransitionResult(
                state=ProofState(
                    key=f"proved-identity:{state.key}",
                    description="The normalized polynomial difference is zero.",
                    depth=state.depth + 1,
                    metadata={"certificate": certificate},
                ),
                outcome=SearchOutcome.PROVED,
                reward=1.0,
                verified=True,
                reason="SymPy polynomial normalization established an exact identity.",
                certificate=certificate,
            )
        witness = None
        for value in range(-5, 6):
            evaluated = int(difference.subs(self._symbol, value))
            if evaluated != 0:
                witness = {self._variable: value, "difference": evaluated}
                break
        certificate = {
            "method": "nonzero_polynomial_normal_form",
            "normalized_difference": sp.sstr(difference),
            "counterexample": witness,
            "counterexample_validated": witness is not None,
        }
        return TransitionResult(
            state=ProofState(
                key=f"refuted-identity:{state.key}",
                description="The normalized polynomial difference is nonzero.",
                depth=state.depth + 1,
                metadata={"certificate": certificate},
            ),
            outcome=SearchOutcome.REFUTED,
            reward=1.0,
            verified=True,
            reason="The two polynomial normal forms differ.",
            certificate=certificate,
        )

    def evaluate(self, state: ProofState) -> float:
        return 0.5


@dataclass(frozen=True, slots=True)
class CompositionDependency:
    subgoal_id: str
    certificate: dict[str, Any]


class DivisibilityCompositionEnvironment:
    """Compose independently verified prime-power divisibility certificates."""

    def __init__(
        self,
        *,
        expression: str,
        variable: str,
        target_modulus: int,
        dependencies: list[CompositionDependency],
    ) -> None:
        self.expression = sp.sstr(parse_polynomial_expression(expression, {variable}))
        self.variable = variable
        self.target_modulus = abs(int(target_modulus))
        if self.target_modulus < 1:
            raise ValueError("target_modulus must be positive")
        self.dependencies = dependencies

    def initial_state(self) -> ProofState:
        return ProofState(
            key=json.dumps(
                {
                    "kind": "divisibility_composition",
                    "expression": self.expression,
                    "variable": self.variable,
                    "target_modulus": self.target_modulus,
                    "dependency_ids": [item.subgoal_id for item in self.dependencies],
                },
                sort_keys=True,
            ),
            description=(
                f"Compose verified divisibility lemmas to prove {self.expression} is divisible "
                f"by {self.target_modulus}."
            ),
            metadata={
                "depends_on_lemmas": [item.subgoal_id for item in self.dependencies],
                "target_modulus": self.target_modulus,
            },
        )

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        return [
            ActionProposal(
                key="compose_prime_power_certificates",
                label="Combine verified coprime prime-power divisibility certificates",
                prior=1.0,
                metadata={"edge_type": "lemma_invocation"},
            )
        ]

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        if action.key != "compose_prime_power_certificates":
            raise ValueError(f"Unsupported composition action {action.key!r}.")
        moduli: list[int] = []
        invalid: list[str] = []
        for dependency in self.dependencies:
            certificate = dependency.certificate
            modulus = certificate.get("modulus")
            method = certificate.get("method")
            same_expression = str(certificate.get("expression")) == self.expression
            same_variable = str(certificate.get("variable")) == self.variable
            if (
                method != "complete_residue_exhaustion"
                or not isinstance(modulus, int)
                or modulus < 1
                or not same_expression
                or not same_variable
            ):
                invalid.append(dependency.subgoal_id)
                continue
            moduli.append(modulus)
        combined = 1
        for modulus in moduli:
            combined = math.lcm(combined, modulus)
        if invalid or combined % self.target_modulus != 0:
            certificate = {
                "method": "hierarchical_modulus_composition",
                "dependency_moduli": moduli,
                "combined_lcm": combined,
                "target_modulus": self.target_modulus,
                "invalid_dependency_ids": invalid,
            }
            return TransitionResult(
                state=ProofState(
                    key=f"dead-composition:{state.key}",
                    description="The dependency certificates do not imply the target modulus.",
                    depth=state.depth + 1,
                    metadata={"certificate": certificate},
                ),
                outcome=SearchOutcome.DEAD_END,
                reward=-1.0,
                verified=True,
                reason="Certificate composition failed its deterministic implication check.",
                certificate=certificate,
            )
        certificate = {
            "method": "hierarchical_modulus_composition",
            "expression": self.expression,
            "variable": self.variable,
            "dependency_moduli": moduli,
            "dependency_certificates": [
                dict(dependency.certificate) for dependency in self.dependencies
            ],
            "combined_lcm": combined,
            "modulus": self.target_modulus,
            "argument": (
                "Each prime-power divisibility claim was independently verified. Their least "
                "common multiple is divisible by the target modulus."
            ),
        }
        return TransitionResult(
            state=ProofState(
                key=f"proved-composition:{state.key}",
                description="The verified dependency certificates imply the target claim.",
                depth=state.depth + 1,
                metadata={"certificate": certificate},
            ),
            outcome=SearchOutcome.PROVED,
            reward=1.0,
            verified=True,
            reason="Deterministic LCM composition established the target divisibility claim.",
            certificate=certificate,
        )

    def evaluate(self, state: ProofState) -> float:
        return 0.75
