from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from pathlib import Path
from typing import Any, Protocol

from pydantic import Field

from math_research_agent.core.schemas import StrictBaseModel, utc_now

GENESIS_HASH = "0" * 64


class AuditRecord(StrictBaseModel):
    sequence: int = Field(ge=0)
    timestamp: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    previous_hash: str = Field(min_length=64, max_length=64)
    algorithm: str
    key_id: str | None = None
    event_hash: str = Field(min_length=64, max_length=64)


class AuditVerification(StrictBaseModel):
    valid: bool
    checked_records: int = Field(ge=0)
    first_invalid_sequence: int | None = None
    reason: str = ""


class AuditLogger(Protocol):
    def append(self, event_type: str, payload: dict[str, Any]) -> AuditRecord:
        """Append one immutable logical event to the chain."""

    def verify(self) -> AuditVerification:
        """Verify ordering, links, and cryptographic digests."""


class HashChainAuditLogger:
    """Append-only SHA-256/HMAC-SHA-256 chain usable by agents or an MCP proxy.

    SHA-256 provides tamper evidence. Supplying ``hmac_key`` additionally authenticates
    records to holders of that key. The key itself is never written to the log.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        hmac_key: bytes | None = None,
        key_id: str | None = None,
        buffer_size: int = 1,
        fsync: bool = False,
    ) -> None:
        if buffer_size < 1:
            raise ValueError("buffer_size must be >= 1")
        self.path = Path(path) if path is not None else None
        self._hmac_key = hmac_key
        self._key_id = key_id
        self._buffer_size = buffer_size
        self._fsync = fsync
        self._records: list[AuditRecord] = []
        self._pending_lines: list[str] = []
        self._lock = threading.Lock()
        if self.path is not None and self.path.exists():
            self._records = self._load_records(self.path)
            verification = self.verify()
            if not verification.valid:
                raise ValueError(
                    f"Existing audit chain is invalid at sequence "
                    f"{verification.first_invalid_sequence}: {verification.reason}"
                )

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    def append(self, event_type: str, payload: dict[str, Any]) -> AuditRecord:
        with self._lock:
            sequence = len(self._records)
            previous_hash = self._records[-1].event_hash if self._records else GENESIS_HASH
            unsigned = {
                "sequence": sequence,
                "timestamp": utc_now().isoformat(),
                "event_type": event_type,
                "payload": payload,
                "previous_hash": previous_hash,
                "algorithm": "hmac-sha256" if self._hmac_key is not None else "sha256",
                "key_id": self._key_id,
            }
            record = AuditRecord(
                **unsigned,
                event_hash=self._digest(unsigned),
            )
            if self.path is not None:
                self._pending_lines.append(record.model_dump_json() + "\n")
                if len(self._pending_lines) >= self._buffer_size:
                    self._flush_unlocked()
            self._records.append(record)
            return record

    def flush(self) -> None:
        """Persist buffered JSONL records without changing their hash-chain semantics."""
        with self._lock:
            self._flush_unlocked()

    def close(self) -> None:
        self.flush()

    @property
    def pending_count(self) -> int:
        return len(self._pending_lines)

    def verify(self) -> AuditVerification:
        previous_hash = GENESIS_HASH
        for index, record in enumerate(self._records):
            if record.sequence != index:
                return AuditVerification(
                    valid=False,
                    checked_records=index,
                    first_invalid_sequence=index,
                    reason="Sequence number is not contiguous.",
                )
            if record.previous_hash != previous_hash:
                return AuditVerification(
                    valid=False,
                    checked_records=index,
                    first_invalid_sequence=index,
                    reason="Previous-hash link does not match.",
                )
            unsigned = record.model_dump(exclude={"event_hash"}, mode="json")
            expected = self._digest(unsigned)
            if not hmac.compare_digest(record.event_hash, expected):
                return AuditVerification(
                    valid=False,
                    checked_records=index,
                    first_invalid_sequence=index,
                    reason="Event digest does not match canonical record content.",
                )
            previous_hash = record.event_hash
        return AuditVerification(valid=True, checked_records=len(self._records))

    def _digest(self, unsigned: dict[str, Any]) -> str:
        canonical = json.dumps(
            unsigned,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        if self._hmac_key is not None:
            return hmac.new(self._hmac_key, canonical, hashlib.sha256).hexdigest()
        return hashlib.sha256(canonical).hexdigest()

    def _flush_unlocked(self) -> None:
        if self.path is None or not self._pending_lines:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(self._pending_lines)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            if self._fsync:
                os.fsync(handle.fileno())
        self._pending_lines.clear()

    @staticmethod
    def _load_records(path: Path) -> list[AuditRecord]:
        records: list[AuditRecord] = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(AuditRecord.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid audit JSONL at line {line_number}.") from exc
        return records
