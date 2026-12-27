from __future__ import annotations

import argparse
import json
from pathlib import Path

from math_research_agent.literature.analogy import CrossDomainAnalogyEngine
from math_research_agent.literature.store import SQLiteLiteratureStore
from math_research_agent.llm.cli import add_llm_provider_arguments, build_llm_provider, close_llm_provider
from math_research_agent.proof_search.hierarchical import DefaultSubgoalEnvironmentResolver
from math_research_agent.proof_search.models import SearchLimits
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.stress import LemmaStressTester
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate cross-domain analogy proposals from a local literature index."
    )
    parser.add_argument("problem")
    parser.add_argument("--literature-store", type=Path, required=True)
    parser.add_argument("--domain")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.0)
    parser.add_argument("--stress-test", action="store_true")
    parser.add_argument("--max-modulus", type=int, default=512)
    parser.add_argument("--output", type=Path)
    add_llm_provider_arguments(parser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    provider = None
    store = SQLiteLiteratureStore(args.literature_store)
    try:
        provider = build_llm_provider(args)
        if provider is None:
            parser.error("Cross-domain analogy generation requires an LLM provider.")
        stress = None
        if args.stress_test:
            proof_resolver = DefaultSubgoalEnvironmentResolver(max_modulus=args.max_modulus)

            def refutation_resolver(statement: str):
                parsed = ClaimParser().parse(statement)
                if parsed.kind != ClaimKind.DIVISIBILITY:
                    return None
                try:
                    return DivisibilityRefutationEnvironment(
                        parsed,
                        max_modulus=args.max_modulus,
                    )
                except ValueError:
                    return None

            stress = LemmaStressTester(
                proof_resolver=proof_resolver,
                refutation_resolver=refutation_resolver,
                proof_limits=SearchLimits(max_iterations=128, timeout_seconds=15.0),
                refutation_limits=SearchLimits(max_iterations=64, timeout_seconds=10.0),
            )
        engine = CrossDomainAnalogyEngine(
            store=store,
            llm_provider=provider,
            stress_tester=stress,
        )
        results = engine.find_analogies(
            args.problem,
            declared_domain=args.domain,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
        )
        payload = {
            "problem": args.problem,
            "analogy_count": len(results),
            "analogies": [item.to_payload() for item in results],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        print(text, end="")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
    finally:
        close_llm_provider(provider)
        store.close()


if __name__ == "__main__":
    main()
