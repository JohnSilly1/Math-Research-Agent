from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from math_research_agent.core.schemas import LeanCheckResult


class LeanProofChecker(Protocol):
    name: str

    def check(self, source: str, *, timeout_seconds: float) -> LeanCheckResult:
        """Run Lean on complete source and return kernel/frontend acceptance data."""


@dataclass(frozen=True, slots=True)
class LeanEnvironmentProbe:
    available: bool
    command: tuple[str, ...]
    return_code: int | None
    version: str = ""
    error: str = ""


class LeanCLIProofChecker:
    def __init__(
        self,
        command: Sequence[str] = ("lake", "env", "lean"),
        *,
        project_dir: str | Path | None = None,
        name: str = "lean4-cli",
    ) -> None:
        if not command:
            raise ValueError("Lean checker command must not be empty.")
        self.command = tuple(command)
        self.project_dir = Path(project_dir) if project_dir is not None else None
        self.name = name
        self._probe_cache: LeanEnvironmentProbe | None = None

    def probe(self, *, timeout_seconds: float = 5.0) -> LeanEnvironmentProbe:
        if self._probe_cache is not None:
            return self._probe_cache
        executable = self.command[0]
        if shutil.which(executable) is None:
            self._probe_cache = LeanEnvironmentProbe(
                available=False,
                command=self.command,
                return_code=None,
                error=f"Executable {executable!r} was not found on PATH.",
            )
            return self._probe_cache
        try:
            completed = subprocess.run(
                [*self.command, "--version"],
                cwd=self.project_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._probe_cache = LeanEnvironmentProbe(
                available=False,
                command=self.command,
                return_code=None,
                error=str(exc),
            )
            return self._probe_cache
        version = (completed.stdout or completed.stderr).strip()
        self._probe_cache = LeanEnvironmentProbe(
            available=completed.returncode == 0,
            command=self.command,
            return_code=completed.returncode,
            version=version,
            error="" if completed.returncode == 0 else version,
        )
        return self._probe_cache

    def is_available(self) -> bool:
        return self.probe().available

    def check(self, source: str, *, timeout_seconds: float) -> LeanCheckResult:
        source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        started = time.perf_counter()
        probe = self.probe(timeout_seconds=min(timeout_seconds, 5.0))
        if not probe.available:
            return LeanCheckResult(
                accepted=False,
                return_code=None,
                stderr=f"Lean environment unavailable: {probe.error}",
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                checker_name=self.name,
                lean_version=None,
                source_sha256=source_hash,
                command=list(self.command),
            )
        with tempfile.TemporaryDirectory(prefix="mra-lean-") as tmp_dir:
            source_path = Path(tmp_dir) / "Main.lean"
            source_path.write_text(source, encoding="utf-8")
            command = [*self.command, str(source_path)]
            try:
                completed = subprocess.run(
                    command,
                    cwd=self.project_dir,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                return_code: int | None = completed.returncode
                stdout = completed.stdout
                stderr = completed.stderr
                accepted = completed.returncode == 0
            except subprocess.TimeoutExpired as exc:
                return_code = None
                stdout = _decode_stream(exc.stdout)
                stderr = _decode_stream(exc.stderr) + "\nLean checker timed out."
                accepted = False
            except OSError as exc:
                return_code = None
                stdout = ""
                stderr = str(exc)
                accepted = False
        return LeanCheckResult(
            accepted=accepted,
            return_code=return_code,
            stdout=stdout[-20_000:],
            stderr=stderr[-20_000:],
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            checker_name=self.name,
            lean_version=probe.version,
            source_sha256=source_hash,
            command=command,
        )


def _decode_stream(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
