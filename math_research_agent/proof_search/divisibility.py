from __future__ import annotations

import json
from dataclasses import dataclass

import sympy as sp

from math_research_agent.proof_search.models import (
    ActionProposal,
    ProofState,
    SearchOutcome,
    TransitionResult,
)
from math_research_agent.research.claim_parser import ParsedClaim, parse_polynomial_expression


@dataclass(frozen=True, slots=True)
class DivisibilitySearchData:
    expression: str
    variable: str
    modulus: int
    factorization: str | None = None
    sampled: bool = False
    decomposed: bool = False

    def state_key(self) -> str:
        return json.dumps(
            {
                "expression": self.expression,
                "variable": self.variable,
                "modulus": self.modulus,
                "factorization": self.factorization,
                "sampled": self.sampled,
                "decomposed": self.decomposed,
            },
            sort_keys=True,
            separators=(",", ":"),
        )


class DivisibilityProofEnvironment:
    """Deterministic proof-search adapter for univariate integer divisibility claims.

    The decisive ``residue_exhaustion`` action is rigorous because integer polynomial
    values modulo ``m`` depend only on the input residue modulo ``m``. This adapter emits
    a complete residue certificate, so a PROVED outcome may be converted to SYMBOLIC
    evidence by the service. It never emits FORMAL evidence.
    """

    def __init__(self, parsed_claim: ParsedClaim, *, max_modulus: int = 128) -> None:
        if parsed_claim.expression is None or not parsed_claim.variables:
            raise ValueError("Divisibility proof search requires one expression and variable.")
        if parsed_claim.modulus is None or parsed_claim.modulus == 0:
            raise ValueError("Divisibility proof search requires a nonzero modulus.")
        modulus = abs(parsed_claim.modulus)
        if modulus > max_modulus:
            raise ValueError(f"Modulus {modulus} exceeds proof-search cap {max_modulus}.")
        variable = parsed_claim.variables[0]
        expression = parse_polynomial_expression(
            parsed_claim.expression,
            allowed_variables={variable},
        )
        self._expression = expression
        self._symbol = sp.Symbol(variable)
        self._data = DivisibilitySearchData(
            expression=sp.sstr(expression),
            variable=variable,
            modulus=modulus,
        )

    def initial_state(self) -> ProofState:
        return self._state(self._data, depth=0)

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        data = self._decode(state)
        actions: list[ActionProposal] = []
        if data.factorization is None:
            actions.append(
                ActionProposal(
                    key="factor_expression",
                    label="Factor the polynomial expression",
                    prior=0.25,
                )
            )
        if not data.sampled:
            actions.append(
                ActionProposal(
                    key="sample_small_residues",
                    label="Run a cheap non-proving residue sample",
                    prior=0.10,
                )
            )
        prime_powers = [
            int(prime**exponent)
            for prime, exponent in sorted(sp.factorint(data.modulus).items())
        ]
        if not data.decomposed and len(prime_powers) > 1:
            actions.append(
                ActionProposal(
                    key="decompose_modulus",
                    label="Expose necessary prime-power divisibility conditions",
                    prior=0.20,
                    metadata={"edge_type": "necessary_condition"},
                )
            )
        actions.append(
            ActionProposal(
                key="residue_exhaustion",
                label=f"Check all residue classes modulo {data.modulus}",
                prior=0.65,
            )
        )
        return actions

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        data = self._decode(state)
        if action.key == "factor_expression":
            factored = sp.sstr(sp.factor(self._expression))
            next_data = DivisibilitySearchData(
                expression=data.expression,
                variable=data.variable,
                modulus=data.modulus,
                factorization=factored,
                sampled=data.sampled,
                decomposed=data.decomposed,
            )
            return TransitionResult(
                state=self._state(next_data, depth=state.depth + 1),
                outcome=SearchOutcome.OPEN,
                reward=0.05,
                verified=True,
                reason="SymPy produced a deterministic factorization.",
                certificate={"factorization": factored},
            )

        if action.key == "sample_small_residues":
            residues = list(range(min(data.modulus, 8)))
            evidence = self._residue_evidence(residues, data.modulus)
            failed = next((item for item in evidence if item["remainder"] != 0), None)
            if failed is not None:
                counterexample = {
                    data.variable: failed["residue"],
                    "value": failed["value"],
                    f"remainder_mod_{data.modulus}": failed["remainder"],
                }
                return TransitionResult(
                    state=ProofState(
                        key=f"refuted:{data.state_key()}:{failed['residue']}",
                        description="A residue counterexample refutes the claim.",
                        depth=state.depth + 1,
                        metadata={"counterexample": counterexample},
                    ),
                    outcome=SearchOutcome.REFUTED,
                    reward=1.0,
                    verified=True,
                    reason="A deterministically checked residue violates divisibility.",
                    certificate={
                        "counterexample": counterexample,
                        "counterexample_validated": True,
                        "residue_evidence": evidence,
                    },
                )
            next_data = DivisibilitySearchData(
                expression=data.expression,
                variable=data.variable,
                modulus=data.modulus,
                factorization=data.factorization,
                sampled=True,
                decomposed=data.decomposed,
            )
            return TransitionResult(
                state=self._state(next_data, depth=state.depth + 1),
                outcome=SearchOutcome.OPEN,
                reward=0.05,
                verified=True,
                reason="A bounded sample found no violating residue; this is not a proof.",
                certificate={"residue_evidence": evidence, "sample_only": True},
            )

        if action.key == "decompose_modulus":
            prime_powers = [
                int(prime**exponent)
                for prime, exponent in sorted(sp.factorint(data.modulus).items())
            ]
            conditions = [
                {
                    "condition_key": f"divisibility:{data.expression}:{data.variable}:{modulus}",
                    "statement": (
                        f"{data.expression} is divisible by {modulus} "
                        f"for every integer {data.variable}"
                    ),
                    "modulus": modulus,
                    "target_modulus": data.modulus,
                }
                for modulus in prime_powers
            ]
            next_data = DivisibilitySearchData(
                expression=data.expression,
                variable=data.variable,
                modulus=data.modulus,
                factorization=data.factorization,
                sampled=data.sampled,
                decomposed=True,
            )
            return TransitionResult(
                state=self._state(next_data, depth=state.depth + 1),
                outcome=SearchOutcome.OPEN,
                reward=0.10,
                verified=True,
                reason=(
                    "Prime-power divisibility conditions are necessary for divisibility by "
                    "the full modulus."
                ),
                certificate={
                    "certificate_type": "necessary_conditions",
                    "conditions": conditions,
                    "method": "prime_power_decomposition",
                },
            )

        if action.key == "residue_exhaustion":
            residues = list(range(data.modulus))
            evidence = self._residue_evidence(residues, data.modulus)
            failed = next((item for item in evidence if item["remainder"] != 0), None)
            if failed is not None:
                counterexample = {
                    data.variable: failed["residue"],
                    "value": failed["value"],
                    f"remainder_mod_{data.modulus}": failed["remainder"],
                }
                return TransitionResult(
                    state=ProofState(
                        key=f"refuted:{data.state_key()}:{failed['residue']}",
                        description="A complete residue check found a counterexample.",
                        depth=state.depth + 1,
                        metadata={"counterexample": counterexample},
                    ),
                    outcome=SearchOutcome.REFUTED,
                    reward=1.0,
                    verified=True,
                    reason="A complete residue check refuted the universal divisibility claim.",
                    certificate={
                        "counterexample": counterexample,
                        "counterexample_validated": True,
                        "residue_evidence": evidence,
                    },
                )
            certificate = {
                "method": "complete_residue_exhaustion",
                "modulus": data.modulus,
                "variable": data.variable,
                "expression": data.expression,
                "factorization": data.factorization or sp.sstr(sp.factor(self._expression)),
                "residue_evidence": evidence,
                "argument": (
                    "For an integer polynomial P and positive integer m, P(n) mod m "
                    "depends only on n mod m; all residue classes were checked."
                ),
            }
            return TransitionResult(
                state=ProofState(
                    key=f"proved:{data.state_key()}",
                    description="All residue classes satisfy the divisibility claim.",
                    depth=state.depth + 1,
                    metadata={"certificate": certificate},
                ),
                outcome=SearchOutcome.PROVED,
                reward=1.0,
                verified=True,
                reason="Complete residue exhaustion supplied a deterministic symbolic proof.",
                certificate=certificate,
            )

        raise ValueError(f"Unsupported divisibility action {action.key!r}.")

    def evaluate(self, state: ProofState) -> float:
        data = self._decode(state)
        value = 0.10
        if data.factorization is not None:
            value += 0.10
        if data.sampled:
            value += 0.05
        return min(value, 0.25)

    def _state(self, data: DivisibilitySearchData, *, depth: int) -> ProofState:
        description = f"Prove {data.expression} is divisible by {data.modulus} for all integers {data.variable}."
        return ProofState(
            key=data.state_key(),
            description=description,
            depth=depth,
            metadata={
                "expression": data.expression,
                "variable": data.variable,
                "modulus": data.modulus,
                "factorization": data.factorization,
                "sampled": data.sampled,
                "decomposed": data.decomposed,
            },
        )

    @staticmethod
    def _decode(state: ProofState) -> DivisibilitySearchData:
        data = state.metadata
        return DivisibilitySearchData(
            expression=str(data["expression"]),
            variable=str(data["variable"]),
            modulus=int(data["modulus"]),
            factorization=(str(data["factorization"]) if data.get("factorization") else None),
            sampled=bool(data.get("sampled", False)),
            decomposed=bool(data.get("decomposed", False)),
        )

    def _residue_evidence(self, residues: list[int], modulus: int) -> list[dict[str, int]]:
        evidence: list[dict[str, int]] = []
        for residue in residues:
            value = int(self._expression.subs(self._symbol, residue))
            evidence.append(
                {
                    "residue": residue,
                    "value": value,
                    "remainder": value % modulus,
                }
            )
        return evidence
