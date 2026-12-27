from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

from math_research_agent.core.schemas import LeanCheckResult, LeanTranslation
from math_research_agent.formal.tactic_search import LeanTacticDriver, LeanTacticObservation


def _now() -> str:
    return datetime.now(UTC).isoformat()


class SQLiteLeanTacticCache:
    """Persistent exact-prefix cache for expensive Lean observations.

    Keys include the complete translation, ordered tactic prefix, and a caller-supplied checker
    fingerprint. Unavailability/timeouts are not cached by ``CachingLeanTacticDriver``.
    """

    def __init__(self, path: str | Path, *, checker_fingerprint: str) -> None:
        self.path = str(path)
        self.checker_fingerprint = checker_fingerprint
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS lean_tactic_cache (
              cache_key TEXT PRIMARY KEY,
              checker_fingerprint TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              hits INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def key(self, translation: LeanTranslation, tactics: Sequence[str]) -> str:
        payload = json.dumps(
            {
                "checker": self.checker_fingerprint,
                "translation": translation.model_dump(mode="json"),
                "tactics": list(tactics),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LeanTacticObservation | None:
        row = self.connection.execute(
            "SELECT payload_json FROM lean_tactic_cache WHERE cache_key = ? AND checker_fingerprint = ?",
            (key, self.checker_fingerprint),
        ).fetchone()
        if row is None:
            return None
        with self.connection:
            self.connection.execute(
                "UPDATE lean_tactic_cache SET hits = hits + 1 WHERE cache_key = ?",
                (key,),
            )
        payload = json.loads(row["payload_json"])
        return _observation_from_payload(payload)

    def put(self, key: str, observation: LeanTacticObservation) -> None:
        payload = _observation_to_payload(observation)
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO lean_tactic_cache
                  (cache_key, checker_fingerprint, payload_json, created_at, hits)
                VALUES (?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                  checker_fingerprint=excluded.checker_fingerprint,
                  payload_json=excluded.payload_json,
                  created_at=excluded.created_at
                """,
                (
                    key,
                    self.checker_fingerprint,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    _now(),
                ),
            )

    def stats(self) -> dict[str, int]:
        row = self.connection.execute(
            "SELECT COUNT(*) AS entries, COALESCE(SUM(hits), 0) AS hits FROM lean_tactic_cache"
        ).fetchone()
        return {"entries": int(row["entries"]), "hits": int(row["hits"])}


class CachingLeanTacticDriver:
    def __init__(self, base: LeanTacticDriver, cache: SQLiteLeanTacticCache) -> None:
        self.base = base
        self.cache = cache

    def inspect(
        self,
        translation: LeanTranslation,
        tactics: Sequence[str],
        *,
        timeout_seconds: float,
    ) -> LeanTacticObservation:
        key = self.cache.key(translation, tactics)
        cached = self.cache.get(key)
        if cached is not None:
            return LeanTacticObservation(
                valid=cached.valid,
                solved=cached.solved,
                goals=cached.goals,
                exact_check=cached.exact_check,
                prefix_check=cached.prefix_check,
                exact_source=cached.exact_source,
                diagnostic_source=cached.diagnostic_source,
                reason=f"cache hit: {cached.reason}",
            )
        observation = self.base.inspect(
            translation,
            tactics,
            timeout_seconds=timeout_seconds,
        )
        if _cacheable(observation):
            self.cache.put(key, observation)
        return observation


def _cacheable(observation: LeanTacticObservation) -> bool:
    checks = [observation.exact_check]
    if observation.prefix_check is not None:
        checks.append(observation.prefix_check)
    for check in checks:
        text = f"{check.stdout}\n{check.stderr}".casefold()
        if check.return_code is None or "timeout" in text or "unavailable" in text:
            return False
    return True


def _observation_to_payload(observation: LeanTacticObservation) -> dict:
    return {
        "valid": observation.valid,
        "solved": observation.solved,
        "goals": list(observation.goals),
        "exact_check": observation.exact_check.model_dump(mode="json"),
        "prefix_check": (
            observation.prefix_check.model_dump(mode="json")
            if observation.prefix_check is not None
            else None
        ),
        "exact_source": observation.exact_source,
        "diagnostic_source": observation.diagnostic_source,
        "reason": observation.reason,
    }


def _observation_from_payload(payload: dict) -> LeanTacticObservation:
    return LeanTacticObservation(
        valid=bool(payload["valid"]),
        solved=bool(payload["solved"]),
        goals=tuple(str(item) for item in payload.get("goals", [])),
        exact_check=LeanCheckResult.model_validate(payload["exact_check"]),
        prefix_check=(
            LeanCheckResult.model_validate(payload["prefix_check"])
            if payload.get("prefix_check") is not None
            else None
        ),
        exact_source=str(payload["exact_source"]),
        diagnostic_source=(
            str(payload["diagnostic_source"])
            if payload.get("diagnostic_source") is not None
            else None
        ),
        reason=str(payload.get("reason", "")),
    )
