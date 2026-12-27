from __future__ import annotations

import argparse
import json
from pathlib import Path

from math_research_agent.proof_search.personal_mathlib import PersonalMathlib, ProofCompressor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mine verified proof-search traces for reusable macros.")
    parser.add_argument("database", type=Path, help="PersonalMathlib SQLite database.")
    parser.add_argument("--min-occurrences", type=int, default=3)
    parser.add_argument("--min-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    library = PersonalMathlib(args.database)
    try:
        macros = ProofCompressor(library).mine_macros(
            min_occurrences=args.min_occurrences,
            min_steps=args.min_steps,
            max_steps=args.max_steps,
        )
        payload = [
            {
                "key": macro.key,
                "actions": list(macro.actions),
                "occurrences": macro.occurrences,
                "example_problems": list(macro.example_problems),
            }
            for macro in macros
        ]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(payload)} proof macros to {args.output}")
    finally:
        library.close()


if __name__ == "__main__":
    main()
