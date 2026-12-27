from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import sympy as sp

from math_research_agent.core.schemas import LeanCheckResult, VerificationLevel
from math_research_agent.proof_search.engine import SearchResult
from math_research_agent.proof_search.knowledge import canonical_lemma_key
from math_research_agent.proof_search.models import SearchOutcome
from math_research_agent.research.claim_parser import parse_polynomial_expression


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class PersonalLemma:
    key: str
    statement: str
    verification_level: VerificationLevel
    certificate: dict[str, Any]
    source_problem: str
    source_run_id: str | None = None
    lean_name: str | None = None
    lean_source: str | None = None
    created_at: str = field(default_factory=_utc_iso)


@dataclass(frozen=True, slots=True)
class ProofMacro:
    key: str
    actions: tuple[str, ...]
    occurrences: int
    example_problems: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LemmaUsageStats:
    lemma_key: str
    attempts: int = 0
    successes: int = 0

    @property
    def success_rate(self) -> float:
        # Beta(1, 1) smoothing keeps new lemmas explorable and avoids 0/0.
        return (self.successes + 1.0) / (self.attempts + 2.0)


class PersonalMathlib:
    """Persistent verified lemma library and proof-trace store.

    Symbolic certificates are useful to planning and proof search, but only entries with an
    accepted ``LeanCheckResult`` are exportable as Lean source. This prevents a symbolic
    result from being silently promoted to a formal theorem.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        self._connection.close()

    def add_symbolic_lemma(
        self,
        *,
        statement: str,
        certificate: dict[str, Any],
        source_problem: str,
        source_run_id: str | None = None,
    ) -> PersonalLemma:
        if not _is_admissible_symbolic_certificate(certificate):
            raise ValueError("The certificate is not an admissible deterministic symbolic proof.")
        lemma = PersonalLemma(
            key=canonical_lemma_key(statement),
            statement=statement,
            verification_level=VerificationLevel.SYMBOLIC,
            certificate=dict(certificate),
            source_problem=source_problem,
            source_run_id=source_run_id,
        )
        self._upsert_lemma(lemma)
        return lemma

    def add_formal_lemma(
        self,
        *,
        statement: str,
        lean_name: str,
        lean_source: str,
        checker_result: LeanCheckResult,
        source_problem: str,
        source_run_id: str | None = None,
        certificate: dict[str, Any] | None = None,
    ) -> PersonalLemma:
        if not checker_result.accepted:
            raise ValueError("A formal lemma can be stored only after Lean accepts it.")
        if re.search(r"\b(sorry|admit)\b", lean_source, flags=re.IGNORECASE):
            raise ValueError("A formal lemma containing proof placeholders cannot be stored.")
        source_digest = hashlib.sha256(lean_source.encode("utf-8")).hexdigest()
        if source_digest != checker_result.source_sha256:
            raise ValueError(
                "Lean checker digest does not match the exact source being stored."
            )
        safe_name = _safe_lean_identifier(lean_name)
        if safe_name != lean_name:
            raise ValueError(f"Unsafe Lean lemma name {lean_name!r}.")
        lemma = PersonalLemma(
            key=canonical_lemma_key(statement),
            statement=statement,
            verification_level=VerificationLevel.FORMAL,
            certificate={
                **(certificate or {}),
                "lean_checker": checker_result.model_dump(mode="json"),
            },
            source_problem=source_problem,
            source_run_id=source_run_id,
            lean_name=lean_name,
            lean_source=lean_source,
        )
        self._upsert_lemma(lemma)
        return lemma

    def get(self, key: str) -> PersonalLemma | None:
        row = self._connection.execute(
            "SELECT * FROM personal_lemmas WHERE lemma_key = ?",
            (key,),
        ).fetchone()
        return _lemma_from_row(row) if row is not None else None

    def list_lemmas(
        self,
        *,
        minimum_level: VerificationLevel = VerificationLevel.SYMBOLIC,
        limit: int = 1000,
    ) -> list[PersonalLemma]:
        rows = self._connection.execute(
            """
            SELECT * FROM personal_lemmas
            WHERE verification_level >= ?
            ORDER BY verification_level DESC, created_at ASC
            LIMIT ?
            """,
            (int(minimum_level), int(limit)),
        ).fetchall()
        return [_lemma_from_row(row) for row in rows]

    def record_search_trace(
        self,
        *,
        problem: str,
        result: SearchResult,
        run_id: str | None = None,
    ) -> str:
        trace_id = run_id or _trace_id(problem, result)
        actions = [edge.action.key for edge in result.best_path]
        states = [
            result.dag.nodes[edge.source_id].state.description
            for edge in result.best_path
        ]
        if result.best_path:
            states.append(result.dag.nodes[result.best_path[-1].target_id].state.description)
        payload = {
            "actions": actions,
            "states": states,
            "outcome": result.outcome.value,
            "iterations": result.iterations,
            "elapsed_ms": result.elapsed_ms,
            "terminal_certificate": (
                result.best_path[-1].certificate if result.best_path else {}
            ),
        }
        self._connection.execute(
            """
            INSERT OR REPLACE INTO proof_traces
              (trace_id, problem, outcome, trace_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (trace_id, problem, result.outcome.value, json.dumps(payload, sort_keys=True), _utc_iso()),
        )
        self._connection.commit()
        return trace_id

    def iter_traces(self, *, resolved_only: bool = True) -> Iterable[dict[str, Any]]:
        if resolved_only:
            rows = self._connection.execute(
                "SELECT * FROM proof_traces WHERE outcome IN ('proved', 'refuted') ORDER BY created_at"
            )
        else:
            rows = self._connection.execute("SELECT * FROM proof_traces ORDER BY created_at")
        for row in rows:
            payload = json.loads(row["trace_json"])
            yield {
                "trace_id": row["trace_id"],
                "problem": row["problem"],
                "outcome": row["outcome"],
                **payload,
            }


    def record_lemma_usage(
        self,
        lemma_key: str,
        *,
        success: bool,
        state_key: str = "",
        reason: str = "",
    ) -> None:
        """Record a verified lemma-action attempt without changing theorem status."""
        self._connection.execute(
            """
            INSERT INTO lemma_usage (lemma_key, attempts, successes, last_state_key, last_reason, updated_at)
            VALUES (?, 1, ?, ?, ?, ?)
            ON CONFLICT(lemma_key) DO UPDATE SET
              attempts=lemma_usage.attempts + 1,
              successes=lemma_usage.successes + excluded.successes,
              last_state_key=excluded.last_state_key,
              last_reason=excluded.last_reason,
              updated_at=excluded.updated_at
            """,
            (lemma_key, 1 if success else 0, state_key, reason, _utc_iso()),
        )
        self._connection.commit()

    def lemma_usage_stats(self, lemma_key: str) -> LemmaUsageStats:
        row = self._connection.execute(
            "SELECT attempts, successes FROM lemma_usage WHERE lemma_key = ?",
            (lemma_key,),
        ).fetchone()
        if row is None:
            return LemmaUsageStats(lemma_key=lemma_key)
        return LemmaUsageStats(
            lemma_key=lemma_key,
            attempts=int(row["attempts"]),
            successes=int(row["successes"]),
        )

    def record_lemma_rejection(
        self,
        *,
        statement: str,
        reason: str,
        counterexample: dict[str, Any] | None = None,
    ) -> None:
        key = canonical_lemma_key(statement)
        self._connection.execute(
            """
            INSERT INTO lemma_rejections
              (lemma_key, statement, reason, counterexample_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(lemma_key) DO UPDATE SET
              statement=excluded.statement,
              reason=excluded.reason,
              counterexample_json=excluded.counterexample_json,
              updated_at=excluded.updated_at
            """,
            (
                key,
                statement,
                reason,
                json.dumps(counterexample or {}, sort_keys=True, default=str),
                _utc_iso(),
            ),
        )
        self._connection.commit()

    def known_lemma_rejection(self, statement: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT * FROM lemma_rejections WHERE lemma_key = ?",
            (canonical_lemma_key(statement),),
        ).fetchone()
        if row is None:
            return None
        return {
            "lemma_key": str(row["lemma_key"]),
            "statement": str(row["statement"]),
            "reason": str(row["reason"]),
            "counterexample": json.loads(row["counterexample_json"]),
            "updated_at": str(row["updated_at"]),
        }

    def record_trace_payload(
        self,
        *,
        trace_id: str,
        problem: str,
        outcome: str,
        actions: Iterable[str],
        states: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store an externally produced verified trace for schema/policy mining."""
        payload = {
            "actions": [str(item) for item in actions],
            "states": [str(item) for item in states],
            "outcome": outcome,
            **(metadata or {}),
        }
        self._connection.execute(
            """
            INSERT OR REPLACE INTO proof_traces
              (trace_id, problem, outcome, trace_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (trace_id, problem, outcome, json.dumps(payload, sort_keys=True), _utc_iso()),
        )
        self._connection.commit()

    def record_frontier_attempt(self, payload: dict[str, Any]) -> None:
        """Persist one bounded frontier experiment for later audit and curriculum mining."""
        candidate = payload.get("candidate", {})
        attempt_id = str(candidate.get("id", "")).strip()
        if not attempt_id:
            raise ValueError("Frontier attempt payload is missing candidate.id.")
        self._connection.execute(
            """
            INSERT INTO frontier_attempts
              (attempt_id, parent_lemma_key, candidate_statement, direction, status, payload_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(attempt_id) DO UPDATE SET
              parent_lemma_key=excluded.parent_lemma_key,
              candidate_statement=excluded.candidate_statement,
              direction=excluded.direction,
              status=excluded.status,
              payload_json=excluded.payload_json,
              updated_at=excluded.updated_at
            """,
            (
                attempt_id,
                str(candidate.get("parent_lemma_key", "")),
                str(candidate.get("statement", "")),
                str(candidate.get("direction", "")),
                str(payload.get("status", "")),
                json.dumps(payload, sort_keys=True, default=str),
                _utc_iso(),
            ),
        )
        self._connection.commit()

    def iter_frontier_attempts(self, *, status: str | None = None) -> Iterable[dict[str, Any]]:
        if status is None:
            rows = self._connection.execute(
                "SELECT payload_json FROM frontier_attempts ORDER BY updated_at, attempt_id"
            )
        else:
            rows = self._connection.execute(
                "SELECT payload_json FROM frontier_attempts WHERE status = ? ORDER BY updated_at, attempt_id",
                (status,),
            )
        for row in rows:
            payload = json.loads(row["payload_json"])
            if isinstance(payload, dict):
                yield payload

    def save_proof_schema_payload(self, *, schema_key: str, payload: dict[str, Any]) -> None:
        self._connection.execute(
            """
            INSERT INTO proof_schemas (schema_key, schema_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(schema_key) DO UPDATE SET
              schema_json=excluded.schema_json,
              updated_at=excluded.updated_at
            """,
            (schema_key, json.dumps(payload, sort_keys=True, default=str), _utc_iso()),
        )
        self._connection.commit()

    def iter_proof_schema_payloads(self) -> Iterable[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT schema_json FROM proof_schemas ORDER BY updated_at DESC, schema_key"
        )
        for row in rows:
            payload = json.loads(row["schema_json"])
            if isinstance(payload, dict):
                yield payload

    def export_lean_module(self, path: str | Path, *, module_doc: str = "PersonalMathlib") -> Path:
        formal = [
            lemma
            for lemma in self.list_lemmas(minimum_level=VerificationLevel.FORMAL)
            if lemma.lean_source and lemma.lean_name
        ]
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "import Mathlib",
            "",
            f"/-! {module_doc}: generated only from Lean-accepted lemmas. -/",
            "",
        ]
        for lemma in formal:
            lines.append(f"-- source: {lemma.source_problem}")
            lines.append(lemma.lean_source.rstrip())
            lines.append("")
        _atomic_write_text(target, "\n".join(lines).rstrip() + "\n")
        return target

    def _upsert_lemma(self, lemma: PersonalLemma) -> None:
        existing = self.get(lemma.key)
        if existing is not None and existing.verification_level > lemma.verification_level:
            return
        self._connection.execute(
            """
            INSERT INTO personal_lemmas
              (lemma_key, statement, verification_level, certificate_json,
               source_problem, source_run_id, lean_name, lean_source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lemma_key) DO UPDATE SET
              statement=excluded.statement,
              verification_level=excluded.verification_level,
              certificate_json=excluded.certificate_json,
              source_problem=excluded.source_problem,
              source_run_id=excluded.source_run_id,
              lean_name=excluded.lean_name,
              lean_source=excluded.lean_source,
              created_at=excluded.created_at
            """,
            (
                lemma.key,
                lemma.statement,
                int(lemma.verification_level),
                json.dumps(lemma.certificate, sort_keys=True, default=str),
                lemma.source_problem,
                lemma.source_run_id,
                lemma.lean_name,
                lemma.lean_source,
                lemma.created_at,
            ),
        )
        self._connection.commit()

    def _initialize(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS personal_lemmas (
              lemma_key TEXT PRIMARY KEY,
              statement TEXT NOT NULL,
              verification_level INTEGER NOT NULL,
              certificate_json TEXT NOT NULL,
              source_problem TEXT NOT NULL,
              source_run_id TEXT,
              lean_name TEXT,
              lean_source TEXT,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS proof_traces (
              trace_id TEXT PRIMARY KEY,
              problem TEXT NOT NULL,
              outcome TEXT NOT NULL,
              trace_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS proof_traces_outcome_idx ON proof_traces(outcome);
            CREATE TABLE IF NOT EXISTS lemma_usage (
              lemma_key TEXT PRIMARY KEY,
              attempts INTEGER NOT NULL DEFAULT 0,
              successes INTEGER NOT NULL DEFAULT 0,
              last_state_key TEXT NOT NULL DEFAULT '',
              last_reason TEXT NOT NULL DEFAULT '',
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lemma_rejections (
              lemma_key TEXT PRIMARY KEY,
              statement TEXT NOT NULL,
              reason TEXT NOT NULL,
              counterexample_json TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS proof_schemas (
              schema_key TEXT PRIMARY KEY,
              schema_json TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS frontier_attempts (
              attempt_id TEXT PRIMARY KEY,
              parent_lemma_key TEXT NOT NULL,
              candidate_statement TEXT NOT NULL,
              direction TEXT NOT NULL,
              status TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS frontier_attempts_status_idx
              ON frontier_attempts(status);
            """
        )
        self._connection.commit()


class ProofCompressor:
    """Mine repeated verified action subsequences as reusable proof-search macros.

    A repeated action sequence is a search macro, not automatically a theorem. Actual
    theorem records are extracted separately from deterministic terminal certificates.
    """

    def __init__(self, library: PersonalMathlib) -> None:
        self.library = library

    def mine_macros(
        self,
        *,
        min_occurrences: int = 3,
        min_steps: int = 2,
        max_steps: int = 6,
        resolved_only: bool = True,
    ) -> list[ProofMacro]:
        if min_occurrences < 2:
            raise ValueError("min_occurrences must be >= 2")
        counts: dict[tuple[str, ...], int] = {}
        examples: dict[tuple[str, ...], list[str]] = {}
        for trace in self.library.iter_traces(resolved_only=resolved_only):
            actions = [str(action) for action in trace.get("actions", [])]
            seen_in_trace: set[tuple[str, ...]] = set()
            for length in range(min_steps, min(max_steps, len(actions)) + 1):
                for start in range(0, len(actions) - length + 1):
                    pattern = tuple(actions[start : start + length])
                    if pattern in seen_in_trace:
                        continue
                    seen_in_trace.add(pattern)
                    counts[pattern] = counts.get(pattern, 0) + 1
                    examples.setdefault(pattern, []).append(str(trace["problem"]))
        macros = [
            ProofMacro(
                key=_macro_key(pattern),
                actions=pattern,
                occurrences=count,
                example_problems=tuple(examples[pattern][:5]),
            )
            for pattern, count in counts.items()
            if count >= min_occurrences
        ]
        return sorted(macros, key=lambda item: (-item.occurrences, -len(item.actions), item.key))

    def extract_terminal_lemma(
        self,
        *,
        problem: str,
        result: SearchResult,
        run_id: str | None = None,
    ) -> PersonalLemma | None:
        if result.outcome != SearchOutcome.PROVED or not result.best_path:
            return None
        certificate = result.best_path[-1].certificate
        if not _is_admissible_symbolic_certificate(certificate):
            return None
        return self.library.add_symbolic_lemma(
            statement=problem,
            certificate=certificate,
            source_problem=problem,
            source_run_id=run_id,
        )


def _lemma_from_row(row: sqlite3.Row) -> PersonalLemma:
    return PersonalLemma(
        key=str(row["lemma_key"]),
        statement=str(row["statement"]),
        verification_level=VerificationLevel(int(row["verification_level"])),
        certificate=json.loads(row["certificate_json"]),
        source_problem=str(row["source_problem"]),
        source_run_id=(str(row["source_run_id"]) if row["source_run_id"] else None),
        lean_name=(str(row["lean_name"]) if row["lean_name"] else None),
        lean_source=(str(row["lean_source"]) if row["lean_source"] else None),
        created_at=str(row["created_at"]),
    )


def validate_symbolic_certificate(certificate: dict[str, Any]) -> bool:
    """Public admission gate that recomputes certificate mathematics."""
    return _is_admissible_symbolic_certificate(certificate)


def _is_admissible_symbolic_certificate(certificate: dict[str, Any]) -> bool:
    """Recompute the mathematical content instead of trusting a method label."""
    method = certificate.get("method")
    try:
        if method == "complete_residue_exhaustion":
            return _validate_residue_certificate(certificate)
        if method == "polynomial_normal_form":
            return _validate_polynomial_identity_certificate(certificate)
        if method == "hierarchical_modulus_composition":
            return _validate_composition_certificate(certificate)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return False
    return False


def _validate_residue_certificate(certificate: dict[str, Any]) -> bool:
    expression_text = certificate.get("expression")
    variable = certificate.get("variable")
    modulus = certificate.get("modulus")
    evidence = certificate.get("residue_evidence")
    if (
        not isinstance(expression_text, str)
        or not isinstance(variable, str)
        or not isinstance(modulus, int)
        or modulus < 1
        or modulus > 100_000
        or not isinstance(evidence, list)
        or len(evidence) != modulus
    ):
        return False
    expression = parse_polynomial_expression(expression_text, {variable})
    symbol = sp.Symbol(variable)
    by_residue: dict[int, dict[str, Any]] = {}
    for item in evidence:
        if not isinstance(item, dict):
            return False
        residue = item.get("residue")
        if not isinstance(residue, int) or residue in by_residue:
            return False
        by_residue[residue] = item
    if set(by_residue) != set(range(modulus)):
        return False
    for residue in range(modulus):
        item = by_residue[residue]
        value = int(expression.subs(symbol, residue))
        if item.get("value") != value or item.get("remainder") != value % modulus:
            return False
        if value % modulus != 0:
            return False
    return True


def _validate_polynomial_identity_certificate(certificate: dict[str, Any]) -> bool:
    lhs_text = certificate.get("lhs")
    rhs_text = certificate.get("rhs")
    if not isinstance(lhs_text, str) or not isinstance(rhs_text, str):
        return False
    identifiers = sorted(
        {
            token
            for token in re.findall(r"[a-z][a-z0-9_]*", f"{lhs_text} {rhs_text}".casefold())
            if len(token) == 1
        }
    )
    if len(identifiers) != 1:
        return False
    variable = identifiers[0]
    lhs = parse_polynomial_expression(lhs_text, {variable})
    rhs = parse_polynomial_expression(rhs_text, {variable})
    normalized = sp.expand(lhs - rhs)
    return normalized == 0 and str(certificate.get("normalized_difference")) == "0"


def _validate_composition_certificate(certificate: dict[str, Any]) -> bool:
    expression = certificate.get("expression")
    variable = certificate.get("variable")
    target_modulus = certificate.get("modulus")
    dependency_moduli = certificate.get("dependency_moduli")
    dependencies = certificate.get("dependency_certificates")
    combined_lcm = certificate.get("combined_lcm")
    if (
        not isinstance(expression, str)
        or not isinstance(variable, str)
        or not isinstance(target_modulus, int)
        or target_modulus < 1
        or not isinstance(dependency_moduli, list)
        or not isinstance(dependencies, list)
        or len(dependencies) != len(dependency_moduli)
        or not isinstance(combined_lcm, int)
    ):
        return False
    computed_lcm = 1
    seen_moduli: list[int] = []
    for expected_modulus, dependency in zip(dependency_moduli, dependencies, strict=True):
        if not isinstance(expected_modulus, int) or not isinstance(dependency, dict):
            return False
        if not _validate_residue_certificate(dependency):
            return False
        if dependency.get("expression") != expression or dependency.get("variable") != variable:
            return False
        if dependency.get("modulus") != expected_modulus:
            return False
        seen_moduli.append(expected_modulus)
        computed_lcm = math.lcm(computed_lcm, expected_modulus)
    return (
        bool(seen_moduli)
        and computed_lcm == combined_lcm
        and computed_lcm % target_modulus == 0
    )


def _safe_lean_identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", value):
        return ""
    return value


def _trace_id(problem: str, result: SearchResult) -> str:
    payload = f"{problem}\0{result.outcome.value}\0{result.iterations}\0{result.elapsed_ms}"
    return f"TR-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:20]}"


def _macro_key(actions: tuple[str, ...]) -> str:
    return f"MAC-{hashlib.sha256(chr(0).join(actions).encode('utf-8')).hexdigest()[:16]}"


def _atomic_write_text(path: Path, content: str) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
