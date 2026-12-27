from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from math_research_agent.formal.cache import CachingLeanTacticDriver, SQLiteLeanTacticCache
from math_research_agent.formal.checker import LeanCLIProofChecker
from math_research_agent.formal.tactic_search import (
    CriticGuidedTacticGenerator,
    LeanBatchProofSearchService,
    LeanCLITacticDriver,
    StaticLeanTacticGenerator,
)
from math_research_agent.learning.lean_critic import LeanCriticGate, LeanCriticMLP
from math_research_agent.proof_search.models import SearchLimits
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run bounded PUCT over real Lean tactic prefixes."
    )
    parser.add_argument("problem", help="Natural-language claim supported by the Lean translator.")
    parser.add_argument("--lean-command", default="lake env lean")
    parser.add_argument("--lean-project-dir", type=Path)
    parser.add_argument("--tactic", action="append", dest="tactics")
    parser.add_argument("--iterations", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--per-tactic-timeout", type=float, default=30.0)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--max-actions", type=int, default=16)
    parser.add_argument("--personal-mathlib", type=Path)
    parser.add_argument("--lean-critic-model", type=Path)
    parser.add_argument(
        "--lean-cache",
        type=Path,
        help="Persistent exact tactic-prefix cache; avoids recompiling transposed Lean states.",
    )
    parser.add_argument("--critic-threshold", type=float, default=0.90)
    parser.add_argument("--json", type=Path, dest="json_path")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    checker = LeanCLIProofChecker(
        tuple(shlex.split(args.lean_command)),
        project_dir=args.lean_project_dir,
    )
    probe = checker.probe()
    if not probe.available:
        parser.error(f"Lean is unavailable: {probe.error or probe.version}")

    generator = StaticLeanTacticGenerator(args.tactics)
    if args.lean_critic_model is not None:
        critic = LeanCriticMLP.load(args.lean_critic_model)
        generator = CriticGuidedTacticGenerator(
            generator,
            LeanCriticGate(critic, defer_threshold=args.critic_threshold),
        )

    library = PersonalMathlib(args.personal_mathlib) if args.personal_mathlib else None
    cache = None
    driver = LeanCLITacticDriver(checker)
    if args.lean_cache is not None:
        fingerprint = f"{args.lean_command}|{args.lean_project_dir}|{probe.version}"
        cache = SQLiteLeanTacticCache(args.lean_cache, checker_fingerprint=fingerprint)
        driver = CachingLeanTacticDriver(driver, cache)
    try:
        service = LeanBatchProofSearchService(
            checker=checker,
            driver=driver,
            limits=SearchLimits(
                max_iterations=args.iterations,
                timeout_seconds=args.timeout,
                max_depth=args.max_depth,
                max_actions_per_node=args.max_actions,
            ),
            tactic_generator=generator,
            per_tactic_timeout_seconds=args.per_tactic_timeout,
            personal_mathlib=library,
        )
        result = service.solve_claim(args.problem)
        payload = {
            "outcome": result.outcome.value,
            "iterations": result.iterations,
            "elapsed_ms": result.elapsed_ms,
            "reason": result.reason,
            "node_count": len(result.dag.nodes),
            "edge_count": len(result.dag.edges),
            "selected_tactics": [edge.action.metadata.get("tactic", edge.action.label) for edge in result.best_path],
            "terminal_certificate": result.best_path[-1].certificate if result.best_path else {},
            "lean_cache": (cache.stats() if cache is not None else None),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        if args.json_path is not None:
            args.json_path.parent.mkdir(parents=True, exist_ok=True)
            args.json_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    finally:
        if cache is not None:
            cache.close()
        if library is not None:
            library.close()


if __name__ == "__main__":
    main()
