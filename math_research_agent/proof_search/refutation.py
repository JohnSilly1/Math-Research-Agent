from __future__ import annotations

import json
from dataclasses import dataclass

import sympy as sp

from math_research_agent.proof_search.knowledge import (
    SharedProofKnowledge,
    canonical_lemma_key,
)
from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.research.claim_parser import ParsedClaim, parse_polynomial_expression


@dataclass(frozen=True, slots=True)
class RefutationScanData:
    expression: str
    variable: str
    modulus: int
    checked_residues: tuple[int, ...] = ()

    def state_key(self) -> str:
        return json.dumps(
            {
                "mode": "refutation_scan",
                "expression": self.expression,
                "variable": self.variable,
                "modulus": self.modulus,
                "checked_residues": self.checked_residues,
            },
            sort_keys=True,
            separators=(",", ":"),
        )


class DivisibilityRefutationEnvironment:
    """Incremental counterexample search with shared-condition targeting.

    A terminal ``REFUTED`` outcome means the original universal claim is false. Exhausting
    all residue classes without a witness produces ``DEAD_END``. Verified necessary
    conditions published by the proof tree can add targeted residue actions; they guide
    search order but never assign a verdict.
    """

    def __init__(
        self,
        parsed_claim: ParsedClaim,
        *,
        max_modulus: int = 128,
        target_key: str | None = None,
        target_kind: str = "claim",
    ) -> None:
        if parsed_claim.expression is None or not parsed_claim.variables:
            raise ValueError("Refutation search requires one expression and variable.")
        if parsed_claim.modulus is None or parsed_claim.modulus == 0:
            raise ValueError("Refutation search requires a nonzero modulus.")
        modulus = abs(parsed_claim.modulus)
        if modulus > max_modulus:
            raise ValueError(f"Modulus {modulus} exceeds refutation cap {max_modulus}.")
        variable = parsed_claim.variables[0]
        expression = parse_polynomial_expression(
            parsed_claim.expression,
            allowed_variables={variable},
        )
        self._expression = expression
        self._symbol = sp.Symbol(variable)
        self._data = RefutationScanData(
            expression=sp.sstr(expression),
            variable=variable,
            modulus=modulus,
        )
        statement = (
            f"{self._data.expression} is divisible by {modulus} for all integers {variable}"
        )
        self._target_key = target_key or canonical_lemma_key(statement)
        self._target_kind = target_kind
        self._focused_residues: list[int] = []
        self._focused_condition_keys: list[str] = []

    def update_knowledge(self, knowledge: SharedProofKnowledge) -> None:
        """Turn verified necessary conditions into prioritized witness candidates."""
        focused: list[int] = []
        condition_keys: list[str] = []
        for condition in knowledge.necessary_conditions():
            modulus = condition.certificate.get("modulus")
            target_modulus = condition.certificate.get("target_modulus")
            if (
                not isinstance(modulus, int)
                or modulus < 1
                or not isinstance(target_modulus, int)
                or target_modulus != self._data.modulus
                or self._data.modulus % modulus != 0
            ):
                continue
            condition_keys.append(condition.key)
            for residue in range(self._data.modulus):
                value = int(self._expression.subs(self._symbol, residue))
                if value % modulus != 0:
                    focused.append(residue)
        self._focused_residues = list(dict.fromkeys(focused))
        self._focused_condition_keys = list(dict.fromkeys(condition_keys))

    def initial_state(self) -> ProofState:
        return self._state(self._data, depth=0)

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        data = self._decode(state)
        checked = set(data.checked_residues)
        remaining = [residue for residue in range(data.modulus) if residue not in checked]
        if not remaining:
            return []

        actions: list[ActionProposal] = []
        for residue in self._focused_residues:
            if residue in checked:
                continue
            actions.append(
                ActionProposal(
                    key=f"scan_residue:{residue}",
                    label=(
                        f"Test residue {residue}, targeted by a verified necessary condition"
                    ),
                    prior=4.0,
                    metadata={
                        "polarity": "refutation",
                        "targeted": True,
                        "condition_keys": self._focused_condition_keys,
                    },
                )
            )
            if len(actions) >= 4:
                break

        sizes = sorted({1, min(4, len(remaining)), min(16, len(remaining)), len(remaining)})
        actions.extend(
            ActionProposal(
                key=f"scan_next:{size}",
                label=f"Check the next {size} unchecked residue class(es)",
                prior=float(size),
                metadata={"chunk_size": size, "polarity": "refutation"},
            )
            for size in sizes
        )
        return actions

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        data = self._decode(state)
        checked = set(data.checked_residues)
        remaining = [residue for residue in range(data.modulus) if residue not in checked]
        if action.key.startswith("scan_residue:"):
            residue = int(action.key.split(":", 1)[1])
            if residue not in remaining:
                raise ValueError(f"Residue {residue} was already checked or is out of range.")
            residues = [residue]
        elif action.key.startswith("scan_next:"):
            chunk_size = max(1, int(action.key.split(":", 1)[1]))
            residues = remaining[:chunk_size]
        else:
            raise ValueError(f"Unsupported refutation action {action.key!r}.")

        evidence: list[dict[str, int]] = []
        for residue in residues:
            value = int(self._expression.subs(self._symbol, residue))
            remainder = value % data.modulus
            item = {"residue": residue, "value": value, "remainder": remainder}
            evidence.append(item)
            if remainder != 0:
                assignment = {data.variable: residue}
                counterexample = {
                    **assignment,
                    "value": value,
                    f"remainder_mod_{data.modulus}": remainder,
                }
                certificate = {
                    "certificate_type": (
                        "counterexample_to_lemma"
                        if self._target_kind == "lemma"
                        else "counterexample_to_claim"
                    ),
                    "target_key": self._target_key,
                    "target_kind": self._target_kind,
                    "assignment": assignment,
                    "counterexample": counterexample,
                    "counterexample_validated": True,
                    "verifier": "sympy_integer_substitution",
                    "residue_evidence": evidence,
                    "targeted_by_conditions": list(self._focused_condition_keys),
                }
                return TransitionResult(
                    state=ProofState(
                        key=f"refuted:{data.state_key()}:{residue}",
                        description=f"Residue {residue} is a validated counterexample.",
                        depth=state.depth + 1,
                        metadata={
                            "counterexample": counterexample,
                            "target_key": self._target_key,
                            "search_polarity": "refutation",
                        },
                    ),
                    outcome=SearchOutcome.REFUTED,
                    reward=1.0,
                    verified=True,
                    reason="A concrete residue assignment refutes the universal claim.",
                    certificate=certificate,
                )

        next_checked = tuple(sorted(checked | set(residues)))
        next_data = RefutationScanData(
            expression=data.expression,
            variable=data.variable,
            modulus=data.modulus,
            checked_residues=next_checked,
        )
        if len(next_checked) >= data.modulus:
            certificate = {
                "certificate_type": "refutation_exhausted",
                "target_key": self._target_key,
                "target_kind": self._target_kind,
                "checked_residue_count": data.modulus,
                "modulus": data.modulus,
                "last_chunk_evidence": evidence,
                "targeted_by_conditions": list(self._focused_condition_keys),
            }
            return TransitionResult(
                state=self._state(next_data, depth=state.depth + 1),
                outcome=SearchOutcome.DEAD_END,
                reward=-0.25,
                verified=True,
                reason="All residue classes were checked and no counterexample exists.",
                certificate=certificate,
            )
        return TransitionResult(
            state=self._state(next_data, depth=state.depth + 1),
            outcome=SearchOutcome.OPEN,
            reward=0.05,
            verified=True,
            reason=f"No counterexample was found for residues {residues}.",
            certificate={
                "certificate_type": "partial_refutation_scan",
                "target_key": self._target_key,
                "checked_residue_count": len(next_checked),
                "residue_evidence": evidence,
                "targeted_by_conditions": list(self._focused_condition_keys),
            },
        )

    def evaluate(self, state: ProofState) -> float:
        data = self._decode(state)
        coverage = len(data.checked_residues) / max(1, data.modulus)
        return max(-0.2, min(0.0, -0.2 * coverage))

    def _state(self, data: RefutationScanData, *, depth: int) -> ProofState:
        return ProofState(
            key=data.state_key(),
            description=(
                f"Search for a counterexample to divisibility of {data.expression} by "
                f"{data.modulus}; {len(data.checked_residues)} residue classes are checked."
            ),
            depth=depth,
            metadata={
                "expression": data.expression,
                "variable": data.variable,
                "modulus": data.modulus,
                "checked_residues": list(data.checked_residues),
                "target_key": self._target_key,
                "search_polarity": "refutation",
                "focused_condition_keys": list(self._focused_condition_keys),
            },
        )

    @staticmethod
    def _decode(state: ProofState) -> RefutationScanData:
        data = state.metadata
        raw_checked = data.get("checked_residues", [])
        if not isinstance(raw_checked, list):
            raise ValueError("checked_residues must be a list")
        return RefutationScanData(
            expression=str(data["expression"]),
            variable=str(data["variable"]),
            modulus=int(data["modulus"]),
            checked_residues=tuple(sorted({int(value) for value in raw_checked})),
        )
