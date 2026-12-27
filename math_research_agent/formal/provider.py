from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from pydantic import Field, ValidationError

from math_research_agent.core.schemas import (
    FormalProofCandidate,
    LeanTranslation,
    StrictBaseModel,
)
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.sync import run_sync
from math_research_agent.research.claim_parser import ParsedClaim


class FormalProver(Protocol):
    """Candidate generator only; it is never trusted to decide proof validity."""

    name: str

    def propose_proof(
        self,
        claim: ParsedClaim,
        translation: LeanTranslation,
        *,
        timeout_seconds: float,
    ) -> FormalProofCandidate:
        """Return a Lean proof term candidate for an already typed theorem statement."""


class LeanProofProposal(StrictBaseModel):
    proof_term: str = Field(min_length=2, max_length=100_000)


class LLMFormalProver:
    """Use an injected LLM only to propose a Lean proof term.

    The proposal is untrusted. ``FormalProofTool`` still assembles the complete theorem and a
    separate ``LeanProofChecker`` must accept it before the level can become FORMAL.
    """

    name = "llm-formal-prover"

    def __init__(
        self,
        provider: LLMProvider,
        *,
        name: str = "llm-formal-prover",
        model_name: str | None = None,
    ) -> None:
        self.provider = provider
        self.name = name
        self.model_name = model_name or getattr(provider, "model", None)

    def propose_proof(
        self,
        claim: ParsedClaim,
        translation: LeanTranslation,
        *,
        timeout_seconds: float,
    ) -> FormalProofCandidate:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        prompt = json.dumps(
            {
                "protocol": "math-research-agent/formal-candidate-v1",
                "task": "synthesize_lean4_proof_term",
                "claim": claim.model_dump(mode="json"),
                "lean_translation": translation.model_dump(mode="json"),
                "constraints": [
                    "Return only a proof term for the unchanged theorem statement.",
                    "The proof_term must begin with 'by'.",
                    "Do not emit imports, theorem declarations, axioms, or unsafe declarations.",
                    "Do not claim that the proof is valid; Lean will check it independently.",
                ],
                "output_schema": LeanProofProposal.model_json_schema(),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        proposal = run_sync(
            asyncio.wait_for(
                self.provider.complete_json(prompt, LeanProofProposal),
                timeout=timeout_seconds,
            )
        )
        raw = proposal.model_dump_json()
        return FormalProofCandidate(
            proof_term=proposal.proof_term,
            provider_name=self.name,
            model_name=self.model_name,
            raw_response_digest=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            metadata={
                "candidate_only": True,
                "lean_gatekeeper_required": True,
            },
        )


class StaticFormalProver:
    """Supply a pre-generated proof term to the real Lean gatekeeper.

    This is useful for deterministic integration tests, human-provided proofs, and replaying
    external prover output. It never marks the term as valid; only ``LeanProofChecker`` can do so.
    """

    def __init__(
        self,
        proof_term: str,
        *,
        name: str = "static-proof-term",
        model_name: str = "human-or-replayed",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.proof_term = proof_term
        self.name = name
        self.model_name = model_name
        self.metadata = dict(metadata or {})

    @classmethod
    def from_file(cls, path: str | Path) -> StaticFormalProver:
        proof_path = Path(path)
        return cls(
            proof_path.read_text(encoding="utf-8"),
            metadata={"proof_term_path": str(proof_path)},
        )

    def propose_proof(
        self,
        claim: ParsedClaim,
        translation: LeanTranslation,
        *,
        timeout_seconds: float,
    ) -> FormalProofCandidate:
        del claim, translation, timeout_seconds
        return FormalProofCandidate(
            proof_term=self.proof_term,
            provider_name=self.name,
            model_name=self.model_name,
            raw_response_digest=hashlib.sha256(
                self.proof_term.encode("utf-8")
            ).hexdigest(),
            metadata=self.metadata,
        )


class SubprocessFormalProver:
    """Vendor-neutral adapter for a local prover command.

    The command receives one JSON object on stdin and must emit one JSON object containing
    ``proof_term`` on stdout. No shell is used. Published prover weights can therefore be
    wrapped by a small local script without coupling the agent to a serving framework.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        name: str = "subprocess-formal-prover",
        model_name: str = "local-command",
    ) -> None:
        if not command:
            raise ValueError("Formal prover command must not be empty.")
        self.command = tuple(command)
        self.cwd = Path(cwd) if cwd is not None else None
        self.env = dict(env) if env is not None else None
        self.name = name
        self.model_name = model_name

    def propose_proof(
        self,
        claim: ParsedClaim,
        translation: LeanTranslation,
        *,
        timeout_seconds: float,
    ) -> FormalProofCandidate:
        request = json.dumps(
            {
                "task": "synthesize_lean4_proof_term",
                "claim": claim.model_dump(mode="json"),
                "translation": translation.model_dump(mode="json"),
                "output_schema": {"proof_term": "string"},
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        child_env = os.environ.copy()
        if self.env is not None:
            child_env.update(self.env)

        # JSON over stdin/stdout is an explicit UTF-8 protocol. Do not let
        # the Windows system locale (for example cp1251) corrupt Lean symbols.
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"

        completed = subprocess.run(
            list(self.command),
            cwd=self.cwd,
            env=child_env,
            input=request,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=timeout_seconds,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "Formal prover command failed with exit code "
                f"{completed.returncode}: {completed.stderr[-4000:]}"
            )
        try:
            payload = json.loads(_strip_json_fence(completed.stdout))
            proof_term = payload["proof_term"]
            candidate = FormalProofCandidate(
                proof_term=proof_term,
                provider_name=self.name,
                model_name=self.model_name,
                raw_response_digest=hashlib.sha256(
                    completed.stdout.encode("utf-8")
                ).hexdigest(),
                metadata={
                    "command": list(self.command),
                    "stderr": completed.stderr[-4000:],
                },
            )
        except (KeyError, TypeError, json.JSONDecodeError, ValidationError) as exc:
            raise ValueError("Formal prover command returned invalid JSON.") from exc
        return candidate


class OpenAICompatibleFormalProver:
    """Adapter for DeepSeek-Prover/Goedel-Prover served by vLLM or a compatible API.

    The endpoint is expected to expose ``/chat/completions``. Published weights can be
    hosted locally; no vendor-specific SDK is required.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        name: str = "openai-compatible-formal-prover",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def propose_proof(
        self,
        claim: ParsedClaim,
        translation: LeanTranslation,
        *,
        timeout_seconds: float,
    ) -> FormalProofCandidate:
        prompt = self._build_prompt(claim, translation)
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Produce only JSON matching {\"proof_term\": \"by ...\"}. "
                        "Do not emit imports or theorem declarations."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.endpoint}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError("Formal prover request failed.") from exc

        try:
            response_payload = json.loads(raw)
            content = response_payload["choices"][0]["message"]["content"]
            candidate_payload = json.loads(_strip_json_fence(content))
            proof_term = candidate_payload["proof_term"]
            return FormalProofCandidate(
                proof_term=proof_term,
                provider_name=self.name,
                model_name=self.model,
                raw_response_digest=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                metadata={"endpoint": self.endpoint},
            )
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValidationError) as exc:
            raise ValueError("Formal prover returned an invalid structured candidate.") from exc

    @staticmethod
    def _build_prompt(claim: ParsedClaim, translation: LeanTranslation) -> str:
        return json.dumps(
            {
                "task": "synthesize_lean4_proof_term",
                "claim": claim.model_dump(mode="json"),
                "theorem": translation.model_dump(mode="json"),
                "constraints": [
                    "Return a proof term beginning with 'by'.",
                    "Do not change the theorem statement.",
                    "Do not claim success; Lean will check the term independently.",
                ],
                "output": {"proof_term": "string"},
            },
            sort_keys=True,
        )


def _strip_json_fence(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped
