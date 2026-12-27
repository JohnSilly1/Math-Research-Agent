from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any


def canonical_lemma_key(statement: str) -> str:
    normalized = " ".join(statement.strip().split()).casefold()
    return f"lemma:{hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:24]}"


@dataclass(frozen=True, slots=True)
class CounterexampleCertificate:
    target_key: str
    assignment: dict[str, Any]
    witness: dict[str, Any]
    verifier: str
    reason: str
    target_kind: str = "claim"

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "target_key": self.target_key,
                "assignment": self.assignment,
                "witness": self.witness,
                "verifier": self.verifier,
            },
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class NecessaryCondition:
    key: str
    statement: str
    source_state_key: str
    certificate: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KnowledgeEvent:
    sequence: int
    event_type: str
    payload: dict[str, Any]


class SharedProofKnowledge:
    """Verified exchange board shared by proof and refutation searches.

    The board stores certificates, not raw LLM assertions. Publishing a counterexample
    requires a concrete assignment and a verifier identity. Environments may use the
    necessary-condition queue as search guidance, but it never changes a verdict by itself.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counterexamples: dict[str, CounterexampleCertificate] = {}
        self._invalid_lemmas: dict[str, CounterexampleCertificate] = {}
        self._necessary_conditions: dict[str, NecessaryCondition] = {}
        self._events: list[KnowledgeEvent] = []

    def publish_counterexample(self, certificate: CounterexampleCertificate) -> bool:
        fingerprint = certificate.fingerprint()
        with self._lock:
            if fingerprint in self._counterexamples:
                return False
            self._counterexamples[fingerprint] = certificate
            if certificate.target_kind == "lemma":
                self._invalid_lemmas[certificate.target_key] = certificate
            self._append(
                "counterexample_published",
                {
                    "fingerprint": fingerprint,
                    "target_key": certificate.target_key,
                    "target_kind": certificate.target_kind,
                    "assignment": certificate.assignment,
                    "verifier": certificate.verifier,
                    "reason": certificate.reason,
                },
            )
            return True

    def publish_necessary_condition(self, condition: NecessaryCondition) -> bool:
        with self._lock:
            if condition.key in self._necessary_conditions:
                return False
            self._necessary_conditions[condition.key] = condition
            self._append(
                "necessary_condition_published",
                {
                    "key": condition.key,
                    "statement": condition.statement,
                    "source_state_key": condition.source_state_key,
                },
            )
            return True

    def invalid_lemma_keys(self) -> set[str]:
        with self._lock:
            return set(self._invalid_lemmas)

    def invalidation_for(self, lemma_key: str) -> CounterexampleCertificate | None:
        with self._lock:
            return self._invalid_lemmas.get(lemma_key)

    def necessary_conditions(self) -> list[NecessaryCondition]:
        with self._lock:
            return list(self._necessary_conditions.values())

    def counterexamples(self) -> list[CounterexampleCertificate]:
        with self._lock:
            return list(self._counterexamples.values())

    def events(self) -> list[KnowledgeEvent]:
        with self._lock:
            return list(self._events)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counterexample_count": len(self._counterexamples),
                "invalid_lemma_keys": sorted(self._invalid_lemmas),
                "necessary_conditions": [
                    {
                        "key": item.key,
                        "statement": item.statement,
                        "source_state_key": item.source_state_key,
                    }
                    for item in self._necessary_conditions.values()
                ],
                "events": [
                    {
                        "sequence": event.sequence,
                        "event_type": event.event_type,
                        "payload": event.payload,
                    }
                    for event in self._events
                ],
            }

    def _append(self, event_type: str, payload: dict[str, Any]) -> None:
        self._events.append(
            KnowledgeEvent(
                sequence=len(self._events) + 1,
                event_type=event_type,
                payload=dict(payload),
            )
        )
