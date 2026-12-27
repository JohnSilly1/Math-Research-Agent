from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import sympy as sp

from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.sync import run_sync
from math_research_agent.proof_search.hierarchical import (
    ProofSketch,
    SketchGenerator,
    SketchProposalBatch,
)
from math_research_agent.proof_search.models import ActionProposal, ProofState, TransitionResult
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.protocols import ProofSearchEnvironment
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser, ParsedClaim


@dataclass(frozen=True, slots=True)
class AbstractAction:
    kind: str
    parameter_roles: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SchemaParameter:
    name: str
    observed_values: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProofSchema:
    key: str
    name: str
    pattern: tuple[AbstractAction, ...]
    preconditions: tuple[str, ...]
    postconditions: tuple[str, ...]
    parameters: tuple[SchemaParameter, ...]
    occurrences: int
    distinct_problems: int
    example_problems: tuple[str, ...]
    confidence: float

    def to_payload(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "pattern": [asdict(item) for item in self.pattern],
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
            "parameters": [asdict(item) for item in self.parameters],
            "occurrences": self.occurrences,
            "distinct_problems": self.distinct_problems,
            "example_problems": list(self.example_problems),
            "confidence": self.confidence,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ProofSchema":
        return cls(
            key=str(payload["key"]),
            name=str(payload["name"]),
            pattern=tuple(
                AbstractAction(
                    kind=str(item["kind"]),
                    parameter_roles=tuple(str(value) for value in item.get("parameter_roles", [])),
                )
                for item in payload.get("pattern", [])
            ),
            preconditions=tuple(str(item) for item in payload.get("preconditions", [])),
            postconditions=tuple(str(item) for item in payload.get("postconditions", [])),
            parameters=tuple(
                SchemaParameter(
                    name=str(item["name"]),
                    observed_values=tuple(str(value) for value in item.get("observed_values", [])),
                )
                for item in payload.get("parameters", [])
            ),
            occurrences=int(payload.get("occurrences", 0)),
            distinct_problems=int(payload.get("distinct_problems", 0)),
            example_problems=tuple(str(item) for item in payload.get("example_problems", [])),
            confidence=float(payload.get("confidence", 0.0)),
        )


class ProofSchemaMiner:
    """Mine parameterized proof structures rather than concrete action macros."""

    def __init__(self, library: PersonalMathlib) -> None:
        self.library = library

    def mine(
        self,
        *,
        min_occurrences: int = 3,
        min_distinct_problems: int = 3,
        min_steps: int = 2,
        max_steps: int = 12,
        persist: bool = True,
    ) -> list[ProofSchema]:
        if min_occurrences < 2 or min_distinct_problems < 2:
            raise ValueError("Schema mining requires at least two occurrences and problems.")
        groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for trace in self.library.iter_traces(resolved_only=True):
            actions = [str(item) for item in trace.get("actions", [])]
            if not min_steps <= len(actions) <= max_steps:
                continue
            abstract = tuple(_abstract_action(action).kind for action in actions)
            groups[abstract].append(trace)

        schemas: list[ProofSchema] = []
        for pattern_key, traces in groups.items():
            problems = list(dict.fromkeys(str(trace["problem"]) for trace in traces))
            if len(traces) < min_occurrences or len(problems) < min_distinct_problems:
                continue
            action_details = [_abstract_action(action) for action in traces[0].get("actions", [])]
            parameter_values: dict[str, set[str]] = defaultdict(set)
            for trace in traces:
                for index, action in enumerate(trace.get("actions", [])):
                    _, parameters = _action_parameters(str(action))
                    for role, value in parameters.items():
                        parameter_values[f"step_{index}_{role}"].add(value)
            parsed = [ClaimParser().parse(problem) for problem in problems]
            common_preconditions = _common_preconditions(parsed)
            outcomes = Counter(str(trace.get("outcome", "")) for trace in traces)
            postconditions = tuple(f"outcome:{item}" for item in sorted(outcomes))
            parameters = tuple(
                SchemaParameter(name=name, observed_values=tuple(sorted(values)))
                for name, values in sorted(parameter_values.items())
                if len(values) > 1
            )
            digest = hashlib.sha256("\0".join(pattern_key).encode("utf-8")).hexdigest()[:16]
            confidence = min(1.0, (len(traces) / (len(traces) + 2.0)) * (len(problems) / len(traces)))
            schema = ProofSchema(
                key=f"SCH-{digest}",
                name=" → ".join(_humanize_action(item) for item in pattern_key),
                pattern=tuple(action_details),
                preconditions=common_preconditions,
                postconditions=postconditions,
                parameters=parameters,
                occurrences=len(traces),
                distinct_problems=len(problems),
                example_problems=tuple(problems[:5]),
                confidence=confidence,
            )
            schemas.append(schema)
            if persist:
                self.library.save_proof_schema_payload(
                    schema_key=schema.key,
                    payload=schema.to_payload(),
                )
        return sorted(
            schemas,
            key=lambda item: (-item.confidence, -item.distinct_problems, -item.occurrences, item.key),
        )


class ProofSchemaRetriever:
    def __init__(self, library: PersonalMathlib, *, top_k: int = 4) -> None:
        self.library = library
        self.top_k = max(1, top_k)

    def retrieve(self, problem: str) -> list[tuple[ProofSchema, float]]:
        parsed = ClaimParser().parse(problem)
        target_preconditions = set(_claim_preconditions(parsed))
        target_terms = _terms(problem)
        scored: list[tuple[ProofSchema, float]] = []
        for payload in self.library.iter_proof_schema_payloads():
            try:
                schema = ProofSchema.from_payload(payload)
            except (KeyError, TypeError, ValueError):
                continue
            schema_preconditions = set(schema.preconditions)
            if schema_preconditions:
                structural = len(target_preconditions & schema_preconditions) / len(schema_preconditions)
            else:
                structural = 0.0
            lexical = max(
                (_cosine(target_terms, _terms(example)) for example in schema.example_problems),
                default=0.0,
            )
            score = 0.65 * structural + 0.20 * lexical + 0.15 * schema.confidence
            if score > 0:
                scored.append((schema, min(1.0, score)))
        return sorted(scored, key=lambda item: (-item[1], item[0].key))[: self.top_k]


class SchemaGuidedEnvironment:
    """Use abstract schemas as soft PUCT priors; schemas never validate transitions."""

    def __init__(
        self,
        base: ProofSearchEnvironment,
        schemas: Iterable[tuple[ProofSchema, float]],
        *,
        boost: float = 0.75,
    ) -> None:
        self.base = base
        self.schemas = list(schemas)
        self.boost = max(0.0, boost)

    def initial_state(self) -> ProofState:
        return self.base.initial_state()

    def legal_actions(self, state: ProofState) -> list[ActionProposal]:
        actions = list(self.base.legal_actions(state))
        if not actions or not self.schemas:
            return actions
        weights: Counter[str] = Counter()
        for schema, score in self.schemas:
            for index, abstract in enumerate(schema.pattern):
                weights[abstract.kind] += score / (index + 1)
        return [
            ActionProposal(
                key=action.key,
                label=action.label,
                prior=max(0.0, action.prior) * (
                    1.0 + self.boost * weights.get(_abstract_action(action.key).kind, 0.0)
                ),
                metadata={
                    **action.metadata,
                    "schema_prior_boost": self.boost
                    * weights.get(_abstract_action(action.key).kind, 0.0),
                },
            )
            for action in actions
        ]

    def transition(self, state: ProofState, action: ActionProposal) -> TransitionResult:
        return self.base.transition(state, action)

    def evaluate(self, state: ProofState) -> float:
        return self.base.evaluate(state)


class SchemaAwareSketchGenerator:
    """Inject retrieved abstract schemas into high-level LLM planning."""

    def __init__(
        self,
        provider: LLMProvider,
        retriever: ProofSchemaRetriever,
        *,
        fallback: SketchGenerator,
    ) -> None:
        self.provider = provider
        self.retriever = retriever
        self.fallback = fallback
        self.last_error: str | None = None

    def generate(self, problem: str) -> ProofSketch:
        relevant = self.retriever.retrieve(problem)
        schema_context = [
            {
                "name": schema.name,
                "pattern": [item.kind for item in schema.pattern],
                "preconditions": list(schema.preconditions),
                "postconditions": list(schema.postconditions),
                "confidence": schema.confidence,
                "retrieval_score": score,
            }
            for schema, score in relevant
        ]
        prompt = (
            "Create a high-level proof sketch as a DAG of independently verifiable subgoals. "
            "Retrieved proof schemas are planning priors, not evidence. Adapt them only when "
            "their preconditions match. Do not mark any subgoal proved.\n\n"
            f"Problem:\n{problem}\n\nRetrieved schemas:\n"
            f"{json.dumps(schema_context, ensure_ascii=False, sort_keys=True)}"
        )
        try:
            batch = run_sync(self.provider.complete_json(prompt, SketchProposalBatch))
            digest = hashlib.sha256(problem.encode("utf-8")).hexdigest()[:16]
            return ProofSketch(
                id=f"SK-SCHEMA-{digest}",
                problem=problem,
                subgoals=batch.subgoals,
                final_subgoal_id=batch.final_subgoal_id,
                rationale=batch.rationale,
                metadata={
                    "source": "llm_schema_guided_unverified_plan",
                    "retrieved_schema_keys": [schema.key for schema, _ in relevant],
                },
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            sketch = self.fallback.generate(problem)
            return sketch.model_copy(
                update={
                    "metadata": {
                        **sketch.metadata,
                        "schema_guidance_fallback": True,
                        "retrieved_schema_keys": [schema.key for schema, _ in relevant],
                    }
                }
            )

    def revise(
        self,
        sketch: ProofSketch,
        *,
        failed_subgoal_id: str,
        reason: str,
    ) -> ProofSketch | None:
        # Reuse the fallback's deterministic revision policy. A future provider-specific
        # revision call can include the same schema context without changing this contract.
        return self.fallback.revise(
            sketch,
            failed_subgoal_id=failed_subgoal_id,
            reason=reason,
        )


def _abstract_action(action: str) -> AbstractAction:
    kind, parameters = _action_parameters(action)
    return AbstractAction(kind=kind, parameter_roles=tuple(sorted(parameters)))


def _action_parameters(action: str) -> tuple[str, dict[str, str]]:
    if action.startswith("invoke_lemma:"):
        parts = action.split(":")
        return "invoke_lemma", {"lemma": parts[1] if len(parts) > 1 else ""}
    parts = action.split(":")
    kind = re.sub(r"\d+", "{n}", parts[0])
    parameters: dict[str, str] = {}
    for index, part in enumerate(parts[1:]):
        if re.fullmatch(r"-?\d+", part):
            parameters[f"integer_{index}"] = part
        elif part:
            parameters[f"token_{index}"] = part
    return kind, parameters


def _claim_preconditions(parsed: ParsedClaim) -> tuple[str, ...]:
    conditions = [f"claim_kind:{parsed.kind.value}", f"variable_count:{len(parsed.variables)}"]
    if parsed.domain:
        conditions.append(f"domain:{parsed.domain}")
    if parsed.kind == ClaimKind.DIVISIBILITY and parsed.expression and parsed.modulus:
        conditions.append("target:divisibility")
        conditions.append("expression:polynomial")
        conditions.append("arity:univariate" if len(parsed.variables) == 1 else "arity:multivariate")
        modulus = abs(parsed.modulus)
        factor_count = sum(sp.factorint(modulus).values()) if modulus > 0 else 0
        conditions.append(f"modulus_factor_count:{factor_count}")
        if len(parsed.variables) == 1:
            try:
                symbol = sp.Symbol(parsed.variables[0])
                degree = sp.Poly(sp.sympify(parsed.expression), symbol).degree()
                conditions.append(f"polynomial_degree:{degree}")
            except (sp.PolynomialError, TypeError, ValueError):
                pass
    elif parsed.kind == ClaimKind.POLYNOMIAL_EQUATION:
        conditions.extend(["target:equality", "expression:polynomial"])
    return tuple(sorted(set(conditions)))


def _common_preconditions(parsed: list[ParsedClaim]) -> tuple[str, ...]:
    if not parsed:
        return ()
    common = set(_claim_preconditions(parsed[0]))
    for claim in parsed[1:]:
        common &= set(_claim_preconditions(claim))
    return tuple(sorted(common))


def _humanize_action(value: str) -> str:
    return value.replace("_", " ").replace("{n}", "parameter")


def _terms(text: str) -> Counter[str]:
    return Counter(re.findall(r"[a-z_]+|\d+", text.casefold()))


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(key, 0) for key, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0
