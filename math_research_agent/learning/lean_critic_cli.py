from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from math_research_agent.learning.lean_critic import LeanCriticMLP, load_lean_attempts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the CPU Lean rejection critic.")
    parser.add_argument("inputs", nargs="+", type=Path, help="JSONL attempt/audit files.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dimensions", type=int, default=512)
    parser.add_argument("--hidden-units", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    examples = load_lean_attempts(args.inputs)
    if not examples:
        raise SystemExit("No valid Lean attempt records were found.")
    model = LeanCriticMLP(
        dimensions=args.dimensions,
        hidden_units=args.hidden_units,
        seed=args.seed,
    )
    metrics = model.train(
        examples,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(json.dumps(asdict(metrics), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
