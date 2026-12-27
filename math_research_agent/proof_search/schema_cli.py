from __future__ import annotations

import argparse
import json
from pathlib import Path

from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.schemas import ProofSchemaMiner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mine abstract proof schemas from verified traces.")
    parser.add_argument("database", type=Path, help="PersonalMathlib SQLite database.")
    parser.add_argument("--min-occurrences", type=int, default=3)
    parser.add_argument("--min-distinct-problems", type=int, default=3)
    parser.add_argument("--min-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    library = PersonalMathlib(args.database)
    try:
        schemas = ProofSchemaMiner(library).mine(
            min_occurrences=args.min_occurrences,
            min_distinct_problems=args.min_distinct_problems,
            min_steps=args.min_steps,
            max_steps=args.max_steps,
            persist=True,
        )
        payload = [schema.to_payload() for schema in schemas]
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        print(text)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
    finally:
        library.close()


if __name__ == "__main__":
    main()
