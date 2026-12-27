from __future__ import annotations

import argparse
import json
from pathlib import Path

from math_research_agent.literature.analogy import CrossDomainAnalogyEngine
from math_research_agent.literature.store import SQLiteLiteratureStore
from math_research_agent.llm.cli import add_llm_provider_arguments, build_llm_provider, close_llm_provider
from math_research_agent.open_problems.forcing import AdversarialForcer
from math_research_agent.open_problems.models import (
    FrontierEdgeKind,
    OpenProblemActionType,
    OpenProblemDefinition,
)
from math_research_agent.open_problems.service import OpenProblemEnvironment, OpenProblemResearchService
from math_research_agent.open_problems.workspace import OpenProblemWorkspace
from math_research_agent.proof_search.divisibility import DivisibilityProofEnvironment
from math_research_agent.proof_search.frontier import LemmaFrontierExplorer, RuleBasedFrontierModifier
from math_research_agent.proof_search.hierarchical import DefaultSubgoalEnvironmentResolver
from math_research_agent.proof_search.lemmas import AbductiveLemmaGenerator
from math_research_agent.proof_search.models import SearchLimits
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.stress import LemmaStressTester
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Persistent open-problem research workspace.")
    parser.add_argument("--workspace", type=Path, required=True)
    add_llm_provider_arguments(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Create/update an open problem and seed its frontier.")
    init.add_argument("--id", required=True)
    init.add_argument("--title", required=True)
    init.add_argument("--statement", required=True)
    init.add_argument("--domain", required=True)
    init.add_argument("--description", default="")
    init.add_argument("--frontier", action="append", default=[])
    init.add_argument("--frontier-file", type=Path)

    add_node = sub.add_parser("add-node", help="Add an unverified frontier statement.")
    add_node.add_argument("--problem-id", required=True)
    add_node.add_argument("--statement", required=True)
    add_node.add_argument("--rationale", default="")
    add_node.add_argument("--priority", type=float, default=0.5)
    add_node.add_argument("--parent-node-id")

    plan = sub.add_parser("add-plan", help="Register a candidate research plan.")
    plan.add_argument("--problem-id", required=True)
    plan.add_argument("--name", required=True)
    plan.add_argument("--node-id", action="append", required=True)

    run = sub.add_parser("run", help="Run a bounded research cycle with checkpoints.")
    run.add_argument("--problem-id", required=True)
    run.add_argument("--max-actions", type=int, default=10)
    run.add_argument(
        "--action-type",
        action="append",
        choices=[item.value for item in OpenProblemActionType],
    )
    run.add_argument("--max-modulus", type=int, default=512)
    run.add_argument("--iterations", type=int, default=200)
    run.add_argument("--timeout", type=float, default=30.0)
    run.add_argument("--personal-mathlib", type=Path)
    run.add_argument("--literature-store", type=Path)
    run.add_argument("--enable-lemma-invention", action="store_true")
    run.add_argument("--enable-frontier-push", action="store_true")
    run.add_argument("--enable-analogies", action="store_true")
    run.add_argument("--enable-necessity", action="store_true")
    run.add_argument("--output", type=Path)

    status = sub.add_parser("status", help="Show the persisted research graph.")
    status.add_argument("--problem-id", required=True)

    necessity = sub.add_parser("necessity", help="Classify a lemma in current plans.")
    necessity.add_argument("--problem-id", required=True)
    necessity.add_argument("--lemma-node-id", required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    provider = None
    workspace = OpenProblemWorkspace(args.workspace)
    try:
        provider = build_llm_provider(args)
        if args.command == "init":
            frontier = list(args.frontier)
            if args.frontier_file:
                raw = args.frontier_file.read_text(encoding="utf-8")
                try:
                    loaded = json.loads(raw)
                    if not isinstance(loaded, list):
                        raise ValueError("frontier JSON must be a list")
                    frontier.extend(str(item) for item in loaded)
                except json.JSONDecodeError:
                    frontier.extend(line.strip() for line in raw.splitlines() if line.strip())
            definition = OpenProblemDefinition(
                id=args.id,
                title=args.title,
                statement=args.statement,
                domain=args.domain,
                description=args.description,
            )
            env = _build_environment(workspace, provider=provider)
            root = env.initialize(definition, frontier_statements=frontier)
            _print({"problem": definition.model_dump(mode="json"), "root": root.model_dump(mode="json")})
            return
        if args.command == "add-node":
            node = workspace.add_frontier_node(
                problem_id=args.problem_id,
                statement=args.statement,
                rationale=args.rationale,
                priority=args.priority,
                source="user",
            )
            if args.parent_node_id:
                workspace.add_edge(
                    problem_id=args.problem_id,
                    source_node_id=args.parent_node_id,
                    target_node_id=node.id,
                    kind=FrontierEdgeKind.REQUIRES,
                    required=False,
                    rationale="User-registered candidate dependency.",
                )
            _print(node.model_dump(mode="json"))
            return
        if args.command == "add-plan":
            record = workspace.add_plan(
                problem_id=args.problem_id,
                name=args.name,
                node_ids=args.node_id,
            )
            _print(record.model_dump(mode="json"))
            return
        if args.command == "status":
            _print(
                {
                    "summary": workspace.summary(args.problem_id),
                    "nodes": [item.model_dump(mode="json") for item in workspace.list_nodes(args.problem_id)],
                    "edges": [item.model_dump(mode="json") for item in workspace.list_edges(args.problem_id)],
                    "plans": [item.model_dump(mode="json") for item in workspace.list_plans(args.problem_id, active_only=False)],
                }
            )
            return
        if args.command == "necessity":
            report = AdversarialForcer(workspace).force_necessity(
                args.problem_id,
                args.lemma_node_id,
            )
            _print(report.model_dump(mode="json"))
            return
        if args.command == "run":
            personal = PersonalMathlib(args.personal_mathlib) if args.personal_mathlib else None
            literature = SQLiteLiteratureStore(args.literature_store) if args.literature_store else None
            try:
                env = _build_environment(
                    workspace,
                    provider=provider,
                    max_modulus=args.max_modulus,
                    iterations=args.iterations,
                    timeout=args.timeout,
                    personal_mathlib=personal,
                    literature_store=literature,
                    enable_lemma_invention=args.enable_lemma_invention,
                    enable_frontier_push=args.enable_frontier_push,
                    enable_analogies=args.enable_analogies,
                    enable_necessity=args.enable_necessity,
                )
                allowed = (
                    {OpenProblemActionType(item) for item in args.action_type}
                    if args.action_type
                    else None
                )
                result = OpenProblemResearchService(env).run_cycle(
                    args.problem_id,
                    max_actions=args.max_actions,
                    allowed_action_types=allowed,
                )
                payload = {
                    "problem_id": result.problem_id,
                    "actions_considered": result.actions_considered,
                    "actions_executed": result.actions_executed,
                    "results": [item.model_dump(mode="json") for item in result.results],
                    "summary": result.summary,
                }
                _print(payload, output=args.output)
            finally:
                if personal:
                    personal.close()
                if literature:
                    literature.close()
            return
    finally:
        close_llm_provider(provider)
        workspace.close()


def _build_environment(
    workspace: OpenProblemWorkspace,
    *,
    provider=None,
    max_modulus: int = 512,
    iterations: int = 200,
    timeout: float = 30.0,
    personal_mathlib: PersonalMathlib | None = None,
    literature_store: SQLiteLiteratureStore | None = None,
    enable_lemma_invention: bool = False,
    enable_frontier_push: bool = False,
    enable_analogies: bool = False,
    enable_necessity: bool = False,
) -> OpenProblemEnvironment:
    parser = ClaimParser()
    default_resolver = DefaultSubgoalEnvironmentResolver(max_modulus=max_modulus)

    def proof_resolver(statement: str):
        return default_resolver(statement)

    def refutation_resolver(statement: str):
        parsed = parser.parse(statement)
        if parsed.kind != ClaimKind.DIVISIBILITY:
            return None
        try:
            return DivisibilityRefutationEnvironment(parsed, max_modulus=max_modulus)
        except ValueError:
            return None

    limits = SearchLimits(max_iterations=iterations, timeout_seconds=timeout)
    stress = LemmaStressTester(
        proof_resolver=proof_resolver,
        refutation_resolver=refutation_resolver,
        library=personal_mathlib,
        proof_limits=limits,
        refutation_limits=SearchLimits(
            max_iterations=min(iterations, 100),
            timeout_seconds=min(timeout, 15.0),
        ),
    )
    lemma_generator = (
        AbductiveLemmaGenerator(
            resolver=proof_resolver,
            limits=limits,
            llm_provider=provider,
            llm_enabled=provider is not None,
            stress_tester=stress,
        )
        if enable_lemma_invention
        else None
    )
    frontier = (
        LemmaFrontierExplorer(
            library=personal_mathlib,
            stress_tester=stress,
            modifier=RuleBasedFrontierModifier(max_modulus=max_modulus),
        )
        if enable_frontier_push and personal_mathlib is not None
        else None
    )
    analogy = (
        CrossDomainAnalogyEngine(
            store=literature_store,
            llm_provider=provider,
            stress_tester=stress,
        )
        if enable_analogies and literature_store is not None and provider is not None
        else None
    )
    return OpenProblemEnvironment(
        workspace=workspace,
        proof_resolver=proof_resolver,
        refutation_resolver=refutation_resolver,
        proof_limits=limits,
        refutation_limits=SearchLimits(
            max_iterations=min(iterations, 100),
            timeout_seconds=min(timeout, 15.0),
        ),
        lemma_generator=lemma_generator,
        frontier_explorer=frontier,
        analogy_engine=analogy,
        forcer=(AdversarialForcer(workspace) if enable_necessity else None),
        personal_mathlib=personal_mathlib,
    )


def _print(payload: dict, *, output: Path | None = None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
