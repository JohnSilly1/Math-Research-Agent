from __future__ import annotations

import argparse
import json
from pathlib import Path

from math_research_agent.conjectures.generator import ConjectureGenerator, GeneratorConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate bounded symbolic conjecture candidates on CPU."
    )
    parser.add_argument("--expressions", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--max-operations", type=int, default=30)
    parser.add_argument("--max-candidates", type=int, default=100)
    parser.add_argument("--numeric-coincidences", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("conjectures.jsonl"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = GeneratorConfig(
        seed=args.seed,
        max_depth=args.max_depth,
        max_operations=args.max_operations,
        max_candidates=args.max_candidates,
    )
    candidates = ConjectureGenerator(config).discover(
        expression_count=args.expressions,
        include_numeric_coincidences=args.numeric_coincidences,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(candidate.model_dump_json() + "\n" for candidate in candidates),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "candidate_count": len(candidates)}))


if __name__ == "__main__":
    main()
