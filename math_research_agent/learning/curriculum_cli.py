from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from math_research_agent.learning.curriculum import (
    CurriculumBand,
    DivisibilityCurriculumGenerator,
    ReflectiveCurriculum,
    build_incremental_solver,
    write_curriculum_jsonl,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a verified reflective proof curriculum.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--false-fraction", type=float, default=0.25)
    parser.add_argument("--min-iterations", type=int, default=4)
    parser.add_argument("--max-iterations", type=int, default=64)
    parser.add_argument("--search-budget", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    curriculum = ReflectiveCurriculum(
        generator=DivisibilityCurriculumGenerator(
            seed=args.seed,
            false_fraction=args.false_fraction,
        ),
        solver=build_incremental_solver(
            max_iterations=args.search_budget,
            timeout_seconds=args.timeout,
        ),
        band=CurriculumBand(
            min_resolved_iterations=args.min_iterations,
            max_resolved_iterations=args.max_iterations,
        ),
    )
    items = curriculum.run(args.episodes)
    write_curriculum_jsonl(items, args.output)
    counts = Counter(item.disposition.value for item in items)
    print(f"Wrote {len(items)} curriculum episodes to {args.output}")
    for disposition, count in sorted(counts.items()):
        print(f"{disposition}: {count}")


if __name__ == "__main__":
    main()
