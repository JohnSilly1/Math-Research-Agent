from __future__ import annotations

import argparse
import json
from pathlib import Path

from math_research_agent.llm.cli import add_llm_provider_arguments, build_llm_provider, close_llm_provider
from math_research_agent.proof_search.divisibility import DivisibilityProofEnvironment
from math_research_agent.proof_search.frontier import (
    CompositeFrontierModifier,
    FrontierDirection,
    LemmaFrontierExplorer,
    LLMFrontierModifier,
    RuleBasedFrontierModifier,
)
from math_research_agent.proof_search.models import SearchLimits
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.stress import LemmaStressTester
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Push the verified frontier around PersonalMathlib lemmas.")
    parser.add_argument("--personal-mathlib", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--lemma-key")
    target.add_argument("--statement")
    parser.add_argument(
        "--direction",
        action="append",
        choices=[item.value for item in FrontierDirection],
        help="Repeat to explore several directions. Default: strengthen_conclusion.",
    )
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--max-modulus", type=int, default=512)
    parser.add_argument("--refutation-iterations", type=int, default=100)
    parser.add_argument("--proof-iterations", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", type=Path)
    add_llm_provider_arguments(parser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    library = PersonalMathlib(args.personal_mathlib)
    provider = None
    try:
        provider = build_llm_provider(args)
        lemma = library.get(args.lemma_key) if args.lemma_key else None
        if lemma is None and args.statement:
            from math_research_agent.proof_search.knowledge import canonical_lemma_key

            lemma = library.get(canonical_lemma_key(args.statement))
        if lemma is None:
            parser.error("The selected statement is not an admitted PersonalMathlib lemma.")

        def proof_resolver(statement: str):
            parsed = ClaimParser().parse(statement)
            if parsed.kind != ClaimKind.DIVISIBILITY:
                return None
            try:
                return DivisibilityProofEnvironment(parsed, max_modulus=args.max_modulus)
            except ValueError:
                return None

        def refutation_resolver(statement: str):
            parsed = ClaimParser().parse(statement)
            if parsed.kind != ClaimKind.DIVISIBILITY:
                return None
            try:
                return DivisibilityRefutationEnvironment(parsed, max_modulus=args.max_modulus)
            except ValueError:
                return None

        stress = LemmaStressTester(
            proof_resolver=proof_resolver,
            refutation_resolver=refutation_resolver,
            library=library,
            proof_limits=SearchLimits(
                max_iterations=args.proof_iterations,
                timeout_seconds=args.timeout,
            ),
            refutation_limits=SearchLimits(
                max_iterations=args.refutation_iterations,
                timeout_seconds=min(args.timeout, 15.0),
            ),
        )
        modifiers = [RuleBasedFrontierModifier(max_modulus=args.max_modulus)]
        if provider is not None:
            modifiers.append(LLMFrontierModifier(provider))
        explorer = LemmaFrontierExplorer(
            library=library,
            stress_tester=stress,
            modifier=CompositeFrontierModifier(*modifiers),
        )
        directions = [
            FrontierDirection(item)
            for item in (args.direction or [FrontierDirection.STRENGTHEN_CONCLUSION.value])
        ]
        attempts = []
        for direction in directions:
            attempts.extend(
                explorer.push_boundary(
                    lemma,
                    direction,
                    max_candidates=args.max_candidates,
                )
            )
        payload = {
            "lemma_key": lemma.key,
            "statement": lemma.statement,
            "attempt_count": len(attempts),
            "attempts": [item.to_payload() for item in attempts],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        print(text, end="")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
    finally:
        close_llm_provider(provider)
        library.close()


if __name__ == "__main__":
    main()
