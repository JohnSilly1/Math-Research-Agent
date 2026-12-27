from __future__ import annotations

import hashlib
import re

from math_research_agent.core.schemas import (
    ExperimentResult,
    ExperimentStatus,
    FormalAttempt,
    FormalProofCandidate,
    VerificationLevel,
)
from math_research_agent.formal.checker import LeanProofChecker
from math_research_agent.formal.provider import FormalProver
from math_research_agent.formal.translator import FormalTranslationError, Lean4Translator
from math_research_agent.research.claim_parser import ParsedClaim


class FormalProofTool:
    request_name = "formal_proof"
    tool_name = "lean4_formal_prover"

    def __init__(
        self,
        prover: FormalProver,
        checker: LeanProofChecker,
        *,
        translator: Lean4Translator | None = None,
    ) -> None:
        self.prover = prover
        self.checker = checker
        self.translator = translator or Lean4Translator()

    def run(
        self,
        claim: ParsedClaim | None,
        *,
        hypothesis_id: str,
        timeout_seconds: float,
    ) -> ExperimentResult:
        if claim is None:
            return self._unsupported(hypothesis_id, "No typed ParsedClaim is available.")
        try:
            translation = self.translator.translate(
                claim,
                theorem_name=f"mra_{_safe_id_fragment(hypothesis_id)}",
            )
        except FormalTranslationError as exc:
            return self._unsupported(hypothesis_id, str(exc))

        candidate = self.prover.propose_proof(
            claim,
            translation,
            timeout_seconds=timeout_seconds,
        )
        validate_formal_candidate(candidate)
        source = assemble_lean_source(translation.imports, translation.theorem_statement, candidate)
        check = self.checker.check(source, timeout_seconds=timeout_seconds)
        placeholder_free = not contains_proof_placeholder(source)
        accepted = bool(check.accepted and check.return_code == 0 and placeholder_free)
        formal_attempt = FormalAttempt(
            translation=translation,
            candidate=candidate,
            checker=check,
            assembled_lean_source=source,
            accepted_by_lean=accepted,
        )
        if check.return_code is None:
            return ExperimentResult(
                id=f"E-{hypothesis_id}-formal-error",
                hypothesis_id=hypothesis_id,
                tool_name=self.tool_name,
                status=ExperimentStatus.ERROR,
                verification_level=VerificationLevel.UNCHECKED,
                input_data={
                    "claim": claim.normalized_claim,
                    "provider": candidate.provider_name,
                },
                output_data={
                    "lean_accepted": False,
                    "source_sha256": check.source_sha256,
                    "checker_return_code": None,
                },
                error=check.stderr or "Lean checker did not produce an exit code.",
                formal_attempt=formal_attempt,
                notes="The Lean checker failed or timed out; this is not a proof rejection.",
            )
        if accepted:
            return ExperimentResult(
                id=f"E-{hypothesis_id}-formal",
                hypothesis_id=hypothesis_id,
                tool_name=self.tool_name,
                status=ExperimentStatus.FORMAL_ACCEPTED,
                score_delta=1.0,
                verification_level=VerificationLevel.FORMAL,
                input_data={
                    "claim": claim.normalized_claim,
                    "provider": candidate.provider_name,
                },
                output_data={
                    "lean_accepted": True,
                    "source_sha256": check.source_sha256,
                    "theorem_name": translation.theorem_name,
                },
                formal_attempt=formal_attempt,
                notes="Lean accepted the assembled theorem and proof term.",
            )
        return ExperimentResult(
            id=f"E-{hypothesis_id}-formal-rejected",
            hypothesis_id=hypothesis_id,
            tool_name=self.tool_name,
            status=ExperimentStatus.FORMAL_REJECTED,
            verification_level=VerificationLevel.UNCHECKED,
            input_data={
                "claim": claim.normalized_claim,
                "provider": candidate.provider_name,
            },
            output_data={
                "lean_accepted": False,
                "source_sha256": check.source_sha256,
                "checker_return_code": check.return_code,
            },
            formal_attempt=formal_attempt,
            notes="The prover produced a candidate, but Lean did not accept it.",
        )

    def _unsupported(self, hypothesis_id: str, reason: str) -> ExperimentResult:
        return ExperimentResult(
            id=f"E-{hypothesis_id}-formal-unsupported",
            hypothesis_id=hypothesis_id,
            tool_name=self.tool_name,
            status=ExperimentStatus.UNSUPPORTED,
            verification_level=VerificationLevel.UNCHECKED,
            notes=reason,
        )


def assemble_lean_source(
    imports: list[str],
    theorem_statement: str,
    candidate: FormalProofCandidate,
) -> str:
    import_lines = "\n".join(f"import {module}" for module in imports)
    return f"{import_lines}\n\n{theorem_statement} := {candidate.proof_term.strip()}\n"


def validate_formal_candidate(candidate: FormalProofCandidate) -> None:
    proof = candidate.proof_term.strip()
    lowered = proof.lower()
    if not proof.startswith("by"):
        raise ValueError("Formal proof candidate must be a Lean tactic term beginning with 'by'.")
    forbidden = ("\nimport ", "\ntheorem ", "\naxiom ", "\nunsafe ", "\nopaque ")
    padded = "\n" + lowered
    if any(token in padded for token in forbidden):
        raise ValueError("Formal proof candidate contains forbidden top-level declarations.")
    if contains_proof_placeholder(proof):
        raise ValueError("Formal proof candidate contains sorry/admit placeholders.")
    if len(proof) > 100_000:
        raise ValueError("Formal proof candidate is too large.")


def contains_proof_placeholder(source: str) -> bool:
    # Lean accepts `sorry` with a warning and exit code 0. FORMAL therefore needs an
    # explicit source-level placeholder gate in addition to the kernel/frontend exit code.
    without_comments = re.sub(r"/\-.*?\-/|--[^\n]*", " ", source, flags=re.DOTALL)
    return re.search(r"\b(sorry|admit)\b", without_comments, flags=re.IGNORECASE) is not None


def _safe_id_fragment(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return digest
