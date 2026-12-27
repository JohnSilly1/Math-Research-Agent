from __future__ import annotations

from pathlib import Path

from math_research_agent.benchmark.schemas import BenchmarkCase


def load_mini_f2f_manifest(
    manifest_path: str | Path,
    *,
    lean_root: str | Path | None = None,
) -> list[BenchmarkCase]:
    """Load a JSONL subset manifest and validate referenced miniF2F Lean files.

    The upstream repository is intentionally not vendored. Each manifest row uses the common
    BenchmarkCase schema and may set ``lean_file`` relative to ``lean_root``.
    """
    from math_research_agent.benchmark.runner import load_benchmark_jsonl

    cases = load_benchmark_jsonl(manifest_path)
    root = Path(lean_root) if lean_root is not None else None
    for case in cases:
        if case.source != "miniF2F":
            raise ValueError(f"Case {case.id!r} is not labelled source='miniF2F'.")
        if root is not None and case.lean_file is not None:
            lean_path = root / case.lean_file
            if not lean_path.is_file():
                raise FileNotFoundError(f"Missing miniF2F Lean source: {lean_path}")
    return cases
