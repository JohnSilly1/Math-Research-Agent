from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from math_research_agent.core.schemas import VerificationLevel
from math_research_agent.open_problems.models import (
    FrontierEdgeKind,
    FrontierEdgeRecord,
    FrontierNodeRecord,
    FrontierNodeStatus,
    OpenProblemDefinition,
    ResearchPlanRecord,
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


class OpenProblemWorkspace:
    """Persistent research graph for problems that are not one-shot theorem goals."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def close(self) -> None:
        self.connection.close()

    def add_problem(self, definition: OpenProblemDefinition) -> None:
        payload = definition.model_dump_json()
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO open_problems (problem_id, definition_json, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(problem_id) DO UPDATE SET
                  definition_json=excluded.definition_json,
                  updated_at=excluded.updated_at
                """,
                (definition.id, payload, _now(), _now()),
            )

    def get_problem(self, problem_id: str) -> OpenProblemDefinition | None:
        row = self.connection.execute(
            "SELECT definition_json FROM open_problems WHERE problem_id = ?",
            (problem_id,),
        ).fetchone()
        return (
            OpenProblemDefinition.model_validate_json(row["definition_json"])
            if row is not None
            else None
        )

    def add_frontier_node(
        self,
        *,
        problem_id: str,
        statement: str,
        rationale: str = "",
        priority: float = 0.5,
        source: str = "seed",
        node_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FrontierNodeRecord:
        if self.get_problem(problem_id) is None:
            raise ValueError(f"Unknown open problem {problem_id!r}.")
        node_id = node_id or _node_id(problem_id, statement)
        existing = self.get_node(node_id)
        if existing is not None:
            return existing
        now = _now()
        record = FrontierNodeRecord(
            id=node_id,
            problem_id=problem_id,
            statement=statement,
            rationale=rationale,
            priority=priority,
            source=source,
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO frontier_nodes
                  (node_id, problem_id, statement, record_json, status, priority, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.problem_id,
                    record.statement,
                    record.model_dump_json(),
                    record.status.value,
                    record.priority,
                    now,
                    now,
                ),
            )
        return record

    def get_node(self, node_id: str) -> FrontierNodeRecord | None:
        row = self.connection.execute(
            "SELECT record_json FROM frontier_nodes WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        return FrontierNodeRecord.model_validate_json(row["record_json"]) if row else None

    def update_node(
        self,
        node_id: str,
        *,
        status: FrontierNodeStatus | None = None,
        priority: float | None = None,
        verification_level: VerificationLevel | None = None,
        certificate: dict[str, Any] | None = None,
        counterexample: dict[str, Any] | None = None,
        metadata_update: dict[str, Any] | None = None,
    ) -> FrontierNodeRecord:
        current = self.get_node(node_id)
        if current is None:
            raise ValueError(f"Unknown frontier node {node_id!r}.")
        data = current.model_dump(mode="python")
        if status is not None:
            data["status"] = status
        if priority is not None:
            data["priority"] = priority
        if verification_level is not None:
            data["verification_level"] = verification_level
        if certificate is not None:
            data["certificate"] = certificate
        if counterexample is not None:
            data["counterexample"] = counterexample
        if metadata_update:
            data["metadata"] = {**current.metadata, **metadata_update}
        data["updated_at"] = _now()
        record = FrontierNodeRecord.model_validate(data)
        with self.connection:
            self.connection.execute(
                """
                UPDATE frontier_nodes
                SET record_json = ?, status = ?, priority = ?, updated_at = ?
                WHERE node_id = ?
                """,
                (
                    record.model_dump_json(),
                    record.status.value,
                    record.priority,
                    record.updated_at,
                    node_id,
                ),
            )
        return record

    def list_nodes(
        self,
        problem_id: str,
        *,
        statuses: Iterable[FrontierNodeStatus] | None = None,
        limit: int = 10_000,
    ) -> list[FrontierNodeRecord]:
        if statuses is None:
            rows = self.connection.execute(
                """
                SELECT record_json FROM frontier_nodes
                WHERE problem_id = ?
                ORDER BY priority DESC, created_at, node_id LIMIT ?
                """,
                (problem_id, limit),
            ).fetchall()
        else:
            values = [item.value for item in statuses]
            if not values:
                return []
            placeholders = ",".join("?" for _ in values)
            rows = self.connection.execute(
                f"""
                SELECT record_json FROM frontier_nodes
                WHERE problem_id = ? AND status IN ({placeholders})
                ORDER BY priority DESC, created_at, node_id LIMIT ?
                """,
                (problem_id, *values, limit),
            ).fetchall()
        return [FrontierNodeRecord.model_validate_json(row["record_json"]) for row in rows]

    def add_edge(
        self,
        *,
        problem_id: str,
        source_node_id: str,
        target_node_id: str,
        kind: FrontierEdgeKind,
        required: bool = True,
        rationale: str = "",
        certificate: dict[str, Any] | None = None,
    ) -> FrontierEdgeRecord:
        if source_node_id == target_node_id:
            raise ValueError("Self-loop frontier edges are not allowed.")
        if self.get_node(source_node_id) is None or self.get_node(target_node_id) is None:
            raise ValueError("Both frontier edge endpoints must exist.")
        edge_id = _edge_id(problem_id, source_node_id, target_node_id, kind)
        record = FrontierEdgeRecord(
            id=edge_id,
            problem_id=problem_id,
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            kind=kind,
            required=required,
            rationale=rationale,
            certificate=certificate or {},
            created_at=_now(),
        )
        with self.connection:
            self.connection.execute(
                """
                INSERT OR REPLACE INTO frontier_edges
                  (edge_id, problem_id, source_node_id, target_node_id, kind, record_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.problem_id,
                    record.source_node_id,
                    record.target_node_id,
                    record.kind.value,
                    record.model_dump_json(),
                    record.created_at,
                ),
            )
        return record

    def list_edges(self, problem_id: str) -> list[FrontierEdgeRecord]:
        rows = self.connection.execute(
            "SELECT record_json FROM frontier_edges WHERE problem_id = ? ORDER BY created_at, edge_id",
            (problem_id,),
        ).fetchall()
        return [FrontierEdgeRecord.model_validate_json(row["record_json"]) for row in rows]

    def add_plan(
        self,
        *,
        problem_id: str,
        name: str,
        node_ids: Iterable[str],
        active: bool = True,
        plan_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ResearchPlanRecord:
        unique = list(dict.fromkeys(str(item) for item in node_ids))
        if any(self.get_node(item) is None for item in unique):
            raise ValueError("Every plan node must exist in the workspace.")
        plan_id = plan_id or _plan_id(problem_id, name, unique)
        now = _now()
        record = ResearchPlanRecord(
            id=plan_id,
            problem_id=problem_id,
            name=name,
            node_ids=unique,
            active=active,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO research_plans (plan_id, problem_id, record_json, active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                  record_json=excluded.record_json,
                  active=excluded.active,
                  updated_at=excluded.updated_at
                """,
                (plan_id, problem_id, record.model_dump_json(), int(active), now, now),
            )
        return record

    def list_plans(self, problem_id: str, *, active_only: bool = True) -> list[ResearchPlanRecord]:
        if active_only:
            rows = self.connection.execute(
                "SELECT record_json FROM research_plans WHERE problem_id = ? AND active = 1",
                (problem_id,),
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT record_json FROM research_plans WHERE problem_id = ?",
                (problem_id,),
            ).fetchall()
        return [ResearchPlanRecord.model_validate_json(row["record_json"]) for row in rows]

    def record_event(self, problem_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO research_events (problem_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (problem_id, event_type, json.dumps(payload, sort_keys=True, default=str), _now()),
            )

    def iter_events(self, problem_id: str):
        rows = self.connection.execute(
            "SELECT event_type, payload_json, created_at FROM research_events WHERE problem_id = ? ORDER BY sequence",
            (problem_id,),
        )
        for row in rows:
            yield {
                "event_type": row["event_type"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }

    def summary(self, problem_id: str) -> dict[str, Any]:
        nodes = self.list_nodes(problem_id)
        counts: dict[str, int] = {}
        for node in nodes:
            counts[node.status.value] = counts.get(node.status.value, 0) + 1
        return {
            "problem_id": problem_id,
            "node_count": len(nodes),
            "edge_count": len(self.list_edges(problem_id)),
            "plan_count": len(self.list_plans(problem_id, active_only=False)),
            "status_counts": counts,
            "proved_nodes": [node.id for node in nodes if node.status == FrontierNodeStatus.PROVED],
            "refuted_nodes": [node.id for node in nodes if node.status == FrontierNodeStatus.REFUTED],
        }

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS open_problems (
              problem_id TEXT PRIMARY KEY,
              definition_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS frontier_nodes (
              node_id TEXT PRIMARY KEY,
              problem_id TEXT NOT NULL,
              statement TEXT NOT NULL,
              record_json TEXT NOT NULL,
              status TEXT NOT NULL,
              priority REAL NOT NULL,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL,
              FOREIGN KEY(problem_id) REFERENCES open_problems(problem_id)
            );
            CREATE INDEX IF NOT EXISTS frontier_nodes_problem_status_idx
              ON frontier_nodes(problem_id, status, priority);
            CREATE TABLE IF NOT EXISTS frontier_edges (
              edge_id TEXT PRIMARY KEY,
              problem_id TEXT NOT NULL,
              source_node_id TEXT NOT NULL,
              target_node_id TEXT NOT NULL,
              kind TEXT NOT NULL,
              record_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              FOREIGN KEY(problem_id) REFERENCES open_problems(problem_id)
            );
            CREATE TABLE IF NOT EXISTS research_plans (
              plan_id TEXT PRIMARY KEY,
              problem_id TEXT NOT NULL,
              record_json TEXT NOT NULL,
              active INTEGER NOT NULL,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL,
              FOREIGN KEY(problem_id) REFERENCES open_problems(problem_id)
            );
            CREATE TABLE IF NOT EXISTS research_events (
              sequence INTEGER PRIMARY KEY AUTOINCREMENT,
              problem_id TEXT NOT NULL,
              event_type TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              FOREIGN KEY(problem_id) REFERENCES open_problems(problem_id)
            );
            """
        )
        self.connection.commit()


def _node_id(problem_id: str, statement: str) -> str:
    normalized = " ".join(statement.casefold().split())
    digest = hashlib.sha256(f"{problem_id}\0{normalized}".encode("utf-8")).hexdigest()[:16]
    return f"FN-{digest}"


def _edge_id(problem_id: str, source: str, target: str, kind: FrontierEdgeKind) -> str:
    digest = hashlib.sha256(
        f"{problem_id}\0{source}\0{target}\0{kind.value}".encode("utf-8")
    ).hexdigest()[:16]
    return f"FE-{digest}"


def _plan_id(problem_id: str, name: str, node_ids: list[str]) -> str:
    payload = json.dumps([problem_id, name, sorted(node_ids)], sort_keys=True)
    return f"PL-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"
