from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

import sympy as sp

from math_research_agent.core.schemas import (
    Hypothesis,
    ProblemSpec,
    ProblemTaskKind,
    TypedCandidate,
)
from math_research_agent.llm.schemas import HypothesisProposal
from math_research_agent.research.typed_candidate import (
    TypedCandidateParseError,
    TypedCandidateParser,
    parse_typed_candidate_from_hypothesis_fields,
    typed_candidate_integrity_digest,
    typed_candidate_from_metadata,
)

_IDENTITY_VERSION = "candidate-identity-v3"
_TRANSIENT_STRUCTURED_KEYS = {
    "adapter",
    "ansatz_residual",
    "coefficient_factor",
    "discovery_range",
    "sample_range",
    "search_range",
    "tested_range",
}


def candidate_identity_for_typed_candidate(
    typed_candidate: TypedCandidate,
) -> tuple[str, dict[str, Any]]:
    payload = _json_safe(typed_candidate.canonical_payload)
    return _identity_key(payload), payload


def candidate_identity_for_proposal(
    problem: ProblemSpec,
    proposal: HypothesisProposal,
) -> tuple[str, dict[str, Any]]:
    if (
        problem.research_contract is not None
        and problem.research_contract.requires_concrete_answer
    ):
        typed = TypedCandidateParser().parse(
            problem,
            candidate_answer=proposal.candidate_answer,
            candidate_kind=proposal.candidate_kind,
            structured_data=proposal.structured_data,
            fallback_claim=proposal.claim,
        )
        return candidate_identity_for_typed_candidate(typed)
    payload = canonical_candidate_payload(
        task_kind=problem.task_kind,
        candidate_kind=proposal.candidate_kind,
        candidate_answer=proposal.candidate_answer,
        structured_candidate=proposal.structured_data,
        fallback_claim=proposal.claim,
    )
    return _identity_key(payload), payload


def candidate_identity_for_hypothesis(hypothesis: Hypothesis) -> tuple[str, dict[str, Any]]:
    contract = hypothesis.metadata.get("research_contract")
    requires_typed = bool(
        isinstance(contract, Mapping) and contract.get("requires_concrete_answer") is True
    )
    if requires_typed:
        admitted_payload_present = "typed_candidate" in hypothesis.metadata
        if admitted_payload_present:
            typed = typed_candidate_from_metadata(
                hypothesis.metadata,
                candidate_answer=hypothesis.candidate_answer,
                candidate_kind=hypothesis.candidate_kind,
                fallback_claim=hypothesis.claim,
            )
            if typed is not None:
                return candidate_identity_for_typed_candidate(typed)
            # Once admission has stored a typed payload, a digest mismatch is an integrity
            # failure. Never silently reinterpret mutated prose as a new executable candidate,
            # and never let it collide with evidence owned by a valid mathematical candidate.
            hypothesis.metadata["candidate_executable"] = False
            hypothesis.metadata["typed_candidate_integrity_error"] = True
            raw_typed = hypothesis.metadata.get("typed_candidate")
            payload = {
                "version": _IDENTITY_VERSION,
                "task_kind": _task_kind_from_metadata(hypothesis.metadata).value,
                "answer_type": "typed_candidate_integrity_error",
                "admitted_payload_digest": _stable_digest(raw_typed),
                "current_fields_digest": _stable_digest(
                    {
                        "claim": hypothesis.claim,
                        "candidate_answer": hypothesis.candidate_answer,
                        "candidate_kind": hypothesis.candidate_kind,
                        "structured_candidate": hypothesis.metadata.get("structured_candidate"),
                    }
                ),
            }
            return _identity_key(payload), payload
        else:
            try:
                # Backward compatibility only for pre-v0.11.6 serialized state that predates
                # typed admission. Fresh candidates are always parsed by CandidateValidator.
                typed = parse_typed_candidate_from_hypothesis_fields(
                    metadata=hypothesis.metadata,
                    candidate_answer=hypothesis.candidate_answer,
                    candidate_kind=hypothesis.candidate_kind,
                    fallback_claim=hypothesis.claim,
                )
                hypothesis.metadata["typed_candidate"] = typed.model_dump(mode="json")
                hypothesis.metadata["typed_candidate_integrity_digest"] = (
                    typed_candidate_integrity_digest(typed)
                )
                return candidate_identity_for_typed_candidate(typed)
            except TypedCandidateParseError:
                hypothesis.metadata["candidate_executable"] = False
                payload = {
                    "version": _IDENTITY_VERSION,
                    "task_kind": _task_kind_from_metadata(hypothesis.metadata).value,
                    "answer_type": "legacy_untyped_candidate",
                    "current_fields_digest": _stable_digest(
                        {
                            "claim": hypothesis.claim,
                            "candidate_answer": hypothesis.candidate_answer,
                            "candidate_kind": hypothesis.candidate_kind,
                            "structured_candidate": hypothesis.metadata.get("structured_candidate"),
                        }
                    ),
                }
                return _identity_key(payload), payload

    stored = hypothesis.metadata.get("candidate_identity_payload")
    if isinstance(stored, dict) and not requires_typed:
        payload = _json_safe(stored)
        return _identity_key(payload), payload

    task_kind = _task_kind_from_metadata(hypothesis.metadata)
    structured = hypothesis.metadata.get("structured_candidate")
    payload = canonical_candidate_payload(
        task_kind=task_kind,
        candidate_kind=hypothesis.candidate_kind,
        candidate_answer=hypothesis.candidate_answer,
        structured_candidate=structured if isinstance(structured, Mapping) else {},
        fallback_claim=hypothesis.claim,
    )
    return _identity_key(payload), payload


def problem_identity(problem: ProblemSpec | None, fallback_text: str = "") -> str:
    if problem is None:
        payload = {"original_text": _normalize_text(fallback_text)}
    else:
        payload = {
            "task_kind": problem.task_kind.value,
            "domain": problem.domain.value,
            "original_text": _normalize_text(problem.original_text),
            "target_claim": _normalize_text(problem.target_claim),
            "semantic_conventions": problem.semantic_conventions.model_dump(mode="json"),
            "research_contract": (
                problem.research_contract.model_dump(mode="json")
                if problem.research_contract is not None
                else None
            ),
        }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def semantic_evidence_key(
    problem: ProblemSpec | None,
    hypothesis: Hypothesis,
    request_name: str,
) -> str:
    candidate_key, _ = candidate_identity_for_hypothesis(hypothesis)
    payload = {
        "version": "semantic-evidence-v2",
        "problem": problem_identity(problem, hypothesis.metadata.get("original_problem", "")),
        "candidate": candidate_key,
        "request": request_name.strip().lower(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def canonical_candidate_payload(
    *,
    task_kind: ProblemTaskKind,
    candidate_kind: str | None,
    candidate_answer: str | None,
    structured_candidate: Mapping[str, Any] | None,
    fallback_claim: str,
) -> dict[str, Any]:
    structured = dict(structured_candidate or {})
    normalized_kind = _normalize_text(candidate_kind or "")
    answer = (candidate_answer or "").strip()

    if task_kind in {ProblemTaskKind.FIND_ALL, ProblemTaskKind.CLASSIFY}:
        integer_values = _integer_set_from_candidate(answer, structured)
        if integer_values is not None:
            return {
                "version": _IDENTITY_VERSION,
                "task_kind": task_kind.value,
                "answer_type": "integer_set",
                "values": integer_values,
            }

    if task_kind is ProblemTaskKind.FUNCTIONAL_EQUATION:
        families = _function_families(answer, structured)
        if families:
            return {
                "version": _IDENTITY_VERSION,
                "task_kind": task_kind.value,
                "answer_type": "function_families",
                "families": families,
            }

    if task_kind in {ProblemTaskKind.OPTIMIZE_MIN, ProblemTaskKind.OPTIMIZE_MAX}:
        formula = _optimization_formula(answer, structured)
        if formula is not None:
            return {
                "version": _IDENTITY_VERSION,
                "task_kind": task_kind.value,
                "answer_type": "formula",
                "formula": formula,
            }

    projected = _project_structured_candidate(structured)
    if projected:
        return {
            "version": _IDENTITY_VERSION,
            "task_kind": task_kind.value,
            "answer_type": "structured",
            "candidate_kind": normalized_kind,
            "data": projected,
        }

    return {
        "version": _IDENTITY_VERSION,
        "task_kind": task_kind.value,
        "answer_type": "text",
        "candidate_kind": normalized_kind,
        "text": _normalize_text(answer or fallback_claim),
    }


def merge_semantic_hypotheses(primary: Hypothesis, duplicate: Hypothesis) -> Hypothesis:
    """Merge alternate prose/proof routes that denote the same mathematical answer.

    Evidence is not merged here.  This function combines proposal provenance and executable
    routes before tools are scheduled, so one semantic candidate owns one verification state.
    """

    def extend_unique(target: list[str], values: Iterable[str]) -> None:
        for value in values:
            if value and value not in target:
                target.append(value)

    extend_unique(primary.tests_to_run, duplicate.tests_to_run)
    extend_unique(primary.proof_obligations, duplicate.proof_obligations)
    extend_unique(primary.assumptions, duplicate.assumptions)
    extend_unique(primary.expected_consequences, duplicate.expected_consequences)

    routes = primary.metadata.setdefault("alternative_proof_routes", [])
    if not isinstance(routes, list):
        routes = []
        primary.metadata["alternative_proof_routes"] = routes
    if duplicate.proposed_proof_route != primary.proposed_proof_route:
        extend_unique(routes, [duplicate.proposed_proof_route])

    claims = primary.metadata.setdefault("alternative_claims", [])
    if not isinstance(claims, list):
        claims = []
        primary.metadata["alternative_claims"] = claims
    if duplicate.claim != primary.claim:
        extend_unique(claims, [duplicate.claim])

    witnesses = primary.metadata.setdefault("alternative_witnesses", [])
    if not isinstance(witnesses, list):
        witnesses = []
        primary.metadata["alternative_witnesses"] = witnesses
    if duplicate.witness and duplicate.witness != primary.witness:
        extend_unique(witnesses, [duplicate.witness])

    structured_variants = primary.metadata.setdefault(
        "alternative_structured_candidate_proposals",
        [],
    )
    if not isinstance(structured_variants, list):
        structured_variants = []
        primary.metadata["alternative_structured_candidate_proposals"] = structured_variants
    primary_structured = primary.metadata.get("structured_candidate_proposal")
    duplicate_structured = duplicate.metadata.get("structured_candidate_proposal")
    for candidate in (primary_structured, duplicate_structured):
        if isinstance(candidate, dict) and candidate not in structured_variants:
            structured_variants.append(_json_safe(candidate))

    sources = primary.metadata.setdefault("candidate_sources", [])
    if not isinstance(sources, list):
        sources = []
        primary.metadata["candidate_sources"] = sources
    for hypothesis in (primary, duplicate):
        source_record = {
            "hypothesis_id": hypothesis.id,
            "source": hypothesis.metadata.get("source"),
            "swarm_agent_id": hypothesis.metadata.get("swarm_agent_id"),
            "swarm_role": hypothesis.metadata.get("swarm_role"),
            "claim": hypothesis.claim,
            "structured_candidate_proposal": hypothesis.metadata.get(
                "structured_candidate_proposal"
            ),
        }
        if source_record not in sources:
            sources.append(source_record)

    agent_ids = primary.metadata.setdefault("swarm_agent_ids", [])
    if not isinstance(agent_ids, list):
        agent_ids = []
        primary.metadata["swarm_agent_ids"] = agent_ids
    for candidate in (
        primary.metadata.get("swarm_agent_id"),
        duplicate.metadata.get("swarm_agent_id"),
    ):
        if isinstance(candidate, str) and candidate not in agent_ids:
            agent_ids.append(candidate)

    roles = primary.metadata.setdefault("swarm_roles", [])
    if not isinstance(roles, list):
        roles = []
        primary.metadata["swarm_roles"] = roles
    for candidate in (
        primary.metadata.get("swarm_role"),
        duplicate.metadata.get("swarm_role"),
    ):
        if isinstance(candidate, str) and candidate not in roles:
            roles.append(candidate)

    primary.metadata["semantic_duplicate_count"] = int(
        primary.metadata.get("semantic_duplicate_count", 0)
    ) + 1
    return primary


def _stable_digest(value: Any) -> str:
    raw = json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _identity_key(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(_json_safe(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{_IDENTITY_VERSION}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


def _task_kind_from_metadata(metadata: Mapping[str, Any]) -> ProblemTaskKind:
    value = metadata.get("problem_task_kind")
    try:
        return ProblemTaskKind(str(value))
    except ValueError:
        return ProblemTaskKind.UNKNOWN


def _integer_set_from_candidate(
    answer: str,
    structured: Mapping[str, Any],
) -> list[int] | None:
    structured_values = structured.get("candidate_values")
    if isinstance(structured_values, list) and all(
        isinstance(value, int) and not isinstance(value, bool) for value in structured_values
    ):
        return sorted(set(int(value) for value in structured_values))

    compact = answer.strip()
    if not compact:
        return None
    brace = re.search(r"\{\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\}", compact)
    if brace:
        return sorted({int(value) for value in re.findall(r"-?\d+", brace.group(1))})

    plain = re.fullmatch(r"\s*-?\d+\s*", compact)
    if plain:
        return [int(compact)]

    assignment = re.fullmatch(
        r"\s*(?:[A-Za-z][A-Za-z0-9_]*\s*=\s*)?(-?\d+)\s*\.?\s*",
        compact,
    )
    if assignment:
        return [int(assignment.group(1))]

    exact_assignment = re.search(
        r"\b(?:exactly|only|iff|if\s+and\s+only\s+if)\b[^\d-]*"
        r"[A-Za-z][A-Za-z0-9_]*\s*=\s*(-?\d+)\b",
        compact,
        flags=re.IGNORECASE,
    )
    if exact_assignment and len(re.findall(r"-?\d+", compact)) == 1:
        return [int(exact_assignment.group(1))]
    return None


def _function_families(answer: str, structured: Mapping[str, Any]) -> list[str]:
    raw_families = structured.get("families")
    candidates: list[str] = []
    if isinstance(raw_families, list):
        candidates.extend(str(value) for value in raw_families if str(value).strip())
    if not candidates and answer:
        for part in re.split(r"\s+(?:or|или)\s+|;", answer, flags=re.IGNORECASE):
            match = re.search(r"(?:g|f)\s*\(\s*x\s*\)\s*=\s*(.+)", part, flags=re.IGNORECASE)
            if not match:
                continue
            expression = re.split(
                r",\s*(?:for\s+arbitrary|where|with)\b",
                match.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            candidates.append(expression.strip())

    canonical: list[str] = []
    for expression in candidates:
        normalized = _canonical_sympy_expression(expression, preserve_symbol="x")
        if normalized is None:
            normalized = _normalize_text(expression)
        if normalized and normalized not in canonical:
            canonical.append(normalized)
    return sorted(canonical)


def _optimization_formula(answer: str, structured: Mapping[str, Any]) -> str | None:
    candidate = structured.get("formula")
    text = str(candidate).strip() if isinstance(candidate, str) else answer.strip()
    if not text:
        return None
    if "=" in text:
        text = text.split("=", 1)[1].strip()
    text = re.sub(
        r"^.*?\b(?:is|equals)\b\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    normalized = _canonical_sympy_expression(text)
    return normalized or _normalize_text(text)


def _canonical_sympy_expression(text: str, preserve_symbol: str | None = None) -> str | None:
    prepared = text.strip().replace("^", "**").replace("−", "-")
    prepared = prepared.replace("⌊", "floor(").replace("⌋", ")")
    prepared = re.sub(r"\\lfloor\s*", "floor(", prepared)
    prepared = re.sub(r"\s*\\rfloor", ")", prepared)
    prepared = re.sub(
        r"log\s*_\s*2\s*\(([^()]+)\)",
        r"log(\1,2)",
        prepared,
        flags=re.IGNORECASE,
    )
    prepared = re.sub(r"\blog_2\s*\(([^()]+)\)", r"log(\1,2)", prepared)
    prepared = prepared.replace("\\", "")
    try:
        expression = sp.sympify(
            prepared,
            locals={"floor": sp.floor, "ceil": sp.ceiling, "log": sp.log, "sqrt": sp.sqrt},
        )
        expression = sp.expand(expression)
        free = sorted(expression.free_symbols, key=lambda symbol: symbol.name)
        replacements: dict[sp.Symbol, sp.Symbol] = {}
        parameter_index = 0
        variable_index = 0
        for symbol in free:
            if preserve_symbol is not None and symbol.name == preserve_symbol:
                continue
            if preserve_symbol is not None:
                replacements[symbol] = sp.Symbol(f"p{parameter_index}")
                parameter_index += 1
            else:
                replacements[symbol] = sp.Symbol(f"v{variable_index}")
                variable_index += 1
        if replacements:
            expression = expression.xreplace(replacements)
        return sp.srepr(expression)
    except Exception:
        return None


def _project_structured_candidate(structured: Mapping[str, Any]) -> dict[str, Any]:
    projected = {
        str(key): _json_safe(value)
        for key, value in structured.items()
        if str(key) not in _TRANSIENT_STRUCTURED_KEYS
    }
    return dict(sorted(projected.items()))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _normalize_text(text: str) -> str:
    normalized = text.lower().replace("\\", " ").replace("−", "-")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip().rstrip(".?")
