from __future__ import annotations

import argparse
import os
import shlex
from pathlib import Path

from math_research_agent.benchmark.raw_formal import RawFormalAttemptRunner
from math_research_agent.benchmark.runner import (
    BenchmarkRunner,
    load_benchmark_jsonl,
    write_benchmark_report,
)
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.profiles import (
    ArchitectureProfile,
    active_architecture_components,
    apply_architecture_profile,
    profile_integrity,
)
from math_research_agent.formal.checker import LeanCLIProofChecker
from math_research_agent.formal.provider import LLMFormalProver
from math_research_agent.formal.tactic_search import (
    CriticGuidedTacticGenerator,
    LeanTacticSearchFormalProver,
    StaticLeanTacticGenerator,
)
from math_research_agent.learning.lean_critic import LeanCriticGate, LeanCriticMLP
from math_research_agent.proof_search.models import SearchLimits
from math_research_agent.llm.cli import (
    add_llm_provider_arguments,
    build_llm_provider,
    close_llm_provider,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run verification-level-specific Math Research Agent benchmarks."
    )
    parser.add_argument("manifest", type=Path, help="JSONL BenchmarkCase manifest.")
    parser.add_argument("--json", type=Path, default=Path("benchmark-report.json"))
    parser.add_argument("--markdown", type=Path, default=Path("benchmark-report.md"))
    parser.add_argument("--name", default="math-research-agent-benchmark")
    parser.add_argument(
        "--architecture-profile",
        choices=tuple(profile.value for profile in ArchitectureProfile),
        default=os.getenv("MRA_ARCHITECTURE_PROFILE", "research"),
        help=(
            "Coherent subsystem profile. Benchmark mode defaults to research so memory, "
            "negative knowledge, iterative refinement, verification cascade, proof search, "
            "PersonalMathlib, and audit are not silently disabled. Use maximal to add swarm."
        ),
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        help=(
            "State root for profile-managed SQLite stores and audit logs. Defaults to the "
            "PersonalMathlib parent when supplied, otherwise .mra_state."
        ),
    )
    parser.add_argument(
        "--max-run-seconds",
        type=float,
        help="Agent-level wall-clock budget recorded and enforced between bounded stages.",
    )
    parser.add_argument(
        "--swarm-timeout",
        type=float,
        help=(
            "Nominal hypothesis-swarm deadline. The runtime automatically raises it when "
            "needed so it cannot expire before the provider's bounded generation/repair calls."
        ),
    )
    parser.add_argument(
        "--swarm-reasoning-effort",
        choices=("inherit", "low", "medium", "high", "max"),
        help=(
            "Stage-local reasoning effort for short structured swarm candidate generation. "
            "Defaults to medium so global high/max reasoning cannot consume the entire output "
            "budget before emitting the JSON contract."
        ),
    )
    parser.add_argument(
        "--no-agent-reports",
        action="store_true",
        help="Do not embed structured per-attempt agent reports in benchmark JSON.",
    )
    parser.add_argument(
        "--case-report-dir",
        type=Path,
        help="Directory for individual per-case Markdown reports.",
    )
    parser.add_argument(
        "--mode",
        choices=("agent", "raw-formal"),
        default="agent",
        help=(
            "agent runs the complete pipeline. raw-formal performs one direct LLM Lean-term "
            "proposal per attempt and checks it with real Lean."
        ),
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=1,
        help="Separate runs per case. Reports observed success@k and attempt pass rate.",
    )
    parser.add_argument(
        "--allow-shared-memory-across-attempts",
        action="store_true",
        help=(
            "Allow persistent positive/negative memory to carry information between repeated "
            "attempts. Disabled by default to avoid benchmark contamination."
        ),
    )
    formal_mode = parser.add_mutually_exclusive_group()
    formal_mode.add_argument(
        "--llm-formal",
        action="store_true",
        help=(
            "Use the selected LLM to propose Lean proof terms. A real Lean checker remains "
            "mandatory before FORMAL is assigned."
        ),
    )
    formal_mode.add_argument(
        "--lean-proof-search",
        action="store_true",
        help=(
            "Use bounded PUCT over real Lean tactic prefixes and recheck the exact final "
            "candidate through the normal FORMAL gate."
        ),
    )
    parser.add_argument(
        "--lean-command",
        default=os.getenv("MRA_LEAN_COMMAND", "lake env lean"),
    )
    parser.add_argument(
        "--lean-project-dir",
        type=Path,
        default=(Path(value) if (value := os.getenv("MRA_LEAN_PROJECT_DIR")) else None),
    )
    parser.add_argument(
        "--lean-search-tactic",
        action="append",
        dest="lean_search_tactics",
        help="Single-line Lean tactic candidate; repeat to define the search vocabulary.",
    )
    parser.add_argument("--lean-search-iterations", type=int, default=128)
    parser.add_argument("--lean-search-timeout", type=float, default=120.0)
    parser.add_argument("--lean-search-max-depth", type=int, default=16)
    parser.add_argument("--lean-search-per-tactic-timeout", type=float, default=30.0)
    parser.add_argument(
        "--lean-critic-model",
        type=Path,
        help="Optional trained Lean rejection critic; it only adjusts tactic priors.",
    )
    proof_search = parser.add_argument_group("bounded proof-state search")
    proof_search.add_argument(
        "--proof-search",
        action="store_true",
        help=(
            "Enable the bounded proof-state DAG/PUCT layer. Current verified adapter: "
            "univariate integer divisibility."
        ),
    )
    proof_search.add_argument(
        "--proof-search-mode",
        choices=("single", "dual", "hierarchical", "hierarchical-dual"),
        help="Select the proof-search architecture. Supplying this flag enables proof search.",
    )
    proof_search.add_argument(
        "--proof-search-lemma-invention",
        action="store_true",
        help="Enable independently verified abductive bridge lemmas.",
    )
    proof_search.add_argument(
        "--proof-search-max-sketch-revisions",
        type=int,
        help="Maximum number of high-level proof-sketch revisions.",
    )
    proof_search.add_argument(
        "--no-proof-search-lemma-retrieval",
        action="store_true",
        help="Disable PersonalMathlib lemma-as-action retrieval.",
    )
    proof_search.add_argument("--proof-search-lemma-retrieval-top-k", type=int)
    proof_search.add_argument(
        "--no-proof-search-lemma-stress",
        action="store_true",
        help="Disable adversarial stress tests for invented lemmas.",
    )
    proof_search.add_argument(
        "--no-proof-search-schema-guidance",
        action="store_true",
        help="Disable mined abstract proof-schema priors.",
    )
    proof_search.add_argument("--proof-search-schema-top-k", type=int)
    proof_search.add_argument(
        "--personal-mathlib",
        type=Path,
        help="Persist verified lemmas and traces in this SQLite database.",
    )
    proof_search.add_argument(
        "--proof-search-iterations",
        type=int,
        help="Override the proof-search iteration budget.",
    )
    proof_search.add_argument(
        "--proof-search-timeout",
        type=float,
        help="Override the proof-search wall-clock timeout in seconds.",
    )
    proof_search.add_argument(
        "--proof-search-max-modulus",
        type=int,
        help="Maximum modulus accepted by the deterministic residue adapter.",
    )
    absence = parser.add_argument_group("proof by absence")
    absence.add_argument(
        "--no-proof-by-absence",
        action="store_true",
        help="Disable the post-candidate completeness/absence search engine.",
    )
    absence.add_argument(
        "--pbae-llm-attacks",
        action="store_true",
        help=(
            "Allow one bounded structured LLM request to augment deterministic devil's-advocate "
            "attacks. Invariant mining remains CPU-only."
        ),
    )
    absence.add_argument(
        "--no-pbae-llm-attacks",
        action="store_true",
        help="Disable LLM-generated debate attacks while keeping deterministic PBAE attacks.",
    )
    absence.add_argument("--pbae-attack-count", type=int)
    absence.add_argument("--pbae-timeout", type=float)
    absence.add_argument(
        "--pbae-llm-reasoning-effort",
        choices=("low", "medium", "high", "max"),
    )
    absence.add_argument("--pbae-llm-max-tokens", type=int)
    absence.add_argument("--pbae-llm-timeout", type=float)
    absence.add_argument(
        "--no-pbae-closure-backends",
        action="store_true",
        help="Disable industrial Groebner/SMT complement-closure backends.",
    )
    absence.add_argument(
        "--no-pbae-groebner",
        action="store_true",
        help="Disable the SymPy Groebner complement backend.",
    )
    absence.add_argument(
        "--no-pbae-smt",
        action="store_true",
        help="Disable the optional Z3 SMT complement backend.",
    )
    absence.add_argument(
        "--pbae-solver-timeout",
        type=float,
        help="Hard per-backend solver timeout in seconds.",
    )
    add_llm_provider_arguments(parser)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.pbae_llm_attacks and args.no_pbae_llm_attacks:
        parser.error("--pbae-llm-attacks and --no-pbae-llm-attacks are mutually exclusive")
    if args.attempts < 1:
        parser.error("--attempts must be >= 1")
    try:
        llm_provider = build_llm_provider(args)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))

    config = AgentConfig.from_env()
    state_dir = args.state_dir
    if state_dir is None:
        state_dir = (
            args.personal_mathlib.parent
            if args.personal_mathlib is not None
            else Path(".mra_state")
        )
    config = apply_architecture_profile(
        config,
        args.architecture_profile,
        state_dir=state_dir,
    )
    updates: dict[str, object] = {}
    if args.proof_search or args.proof_search_mode is not None:
        updates["proof_search_enabled"] = True
    if args.proof_search_mode is not None:
        updates["proof_search_mode"] = args.proof_search_mode
    if args.proof_search_lemma_invention:
        updates["proof_search_lemma_invention_enabled"] = True
    if args.proof_search_max_sketch_revisions is not None:
        updates["proof_search_max_sketch_revisions"] = args.proof_search_max_sketch_revisions
    if args.no_proof_search_lemma_retrieval:
        updates["proof_search_lemma_retrieval_enabled"] = False
    if args.proof_search_lemma_retrieval_top_k is not None:
        updates["proof_search_lemma_retrieval_top_k"] = args.proof_search_lemma_retrieval_top_k
    if args.no_proof_search_lemma_stress:
        updates["proof_search_lemma_stress_testing_enabled"] = False
    if args.no_proof_search_schema_guidance:
        updates["proof_search_schema_guidance_enabled"] = False
    if args.proof_search_schema_top_k is not None:
        updates["proof_search_schema_top_k"] = args.proof_search_schema_top_k
    if args.personal_mathlib is not None:
        updates["personal_mathlib_enabled"] = True
        updates["personal_mathlib_path"] = str(args.personal_mathlib)
    if args.proof_search_iterations is not None:
        updates["proof_search_iterations"] = args.proof_search_iterations
    if args.proof_search_timeout is not None:
        updates["proof_search_timeout_seconds"] = args.proof_search_timeout
    if args.proof_search_max_modulus is not None:
        updates["proof_search_max_modulus"] = args.proof_search_max_modulus
    if llm_provider is not None:
        updates["llm_enabled"] = True
    if args.max_run_seconds is not None:
        updates["max_run_seconds"] = args.max_run_seconds
    if args.swarm_timeout is not None:
        updates["swarm_timeout_seconds"] = args.swarm_timeout
    if args.swarm_reasoning_effort is not None:
        updates["swarm_reasoning_effort"] = args.swarm_reasoning_effort
    if args.no_proof_by_absence:
        updates["proof_by_absence_enabled"] = False
    if args.pbae_llm_attacks:
        updates["proof_by_absence_llm_attacks_enabled"] = True
    if args.no_pbae_llm_attacks:
        updates["proof_by_absence_llm_attacks_enabled"] = False
    if args.pbae_attack_count is not None:
        updates["proof_by_absence_attack_count"] = args.pbae_attack_count
    if args.pbae_timeout is not None:
        updates["proof_by_absence_timeout_seconds"] = args.pbae_timeout
    if args.pbae_llm_reasoning_effort is not None:
        updates["proof_by_absence_llm_reasoning_effort"] = args.pbae_llm_reasoning_effort
    if args.pbae_llm_max_tokens is not None:
        updates["proof_by_absence_llm_max_tokens"] = args.pbae_llm_max_tokens
    if args.pbae_llm_timeout is not None:
        updates["proof_by_absence_llm_timeout_seconds"] = args.pbae_llm_timeout
    if args.no_pbae_closure_backends:
        updates["proof_by_absence_closure_backends_enabled"] = False
    if args.no_pbae_groebner:
        updates["proof_by_absence_groebner_enabled"] = False
    if args.no_pbae_smt:
        updates["proof_by_absence_smt_enabled"] = False
    if args.pbae_solver_timeout is not None:
        updates["proof_by_absence_solver_timeout_seconds"] = args.pbae_solver_timeout

    prover = None
    checker = None
    formal_requested = args.llm_formal or args.lean_proof_search or args.mode == "raw-formal"
    if args.mode == "raw-formal" and args.lean_proof_search:
        parser.error("--lean-proof-search is an agent-mode formal backend, not a raw-formal mode.")
    if formal_requested:
        if (args.llm_formal or args.mode == "raw-formal") and llm_provider is None:
            parser.error("Formal LLM benchmarking requires --llm-provider.")
        checker = LeanCLIProofChecker(
            tuple(shlex.split(args.lean_command)),
            project_dir=args.lean_project_dir,
        )
        probe = checker.probe()
        if not probe.available:
            parser.error(
                "Real Lean is unavailable; refusing to run unchecked formal candidates: "
                f"{probe.error or probe.version}"
            )
        if args.mode == "agent" and args.lean_proof_search:
            generator = StaticLeanTacticGenerator(args.lean_search_tactics)
            if args.lean_critic_model is not None:
                critic = LeanCriticMLP.load(args.lean_critic_model)
                generator = CriticGuidedTacticGenerator(generator, LeanCriticGate(critic))
            prover = LeanTacticSearchFormalProver(
                checker,
                limits=SearchLimits(
                    max_iterations=args.lean_search_iterations,
                    timeout_seconds=args.lean_search_timeout,
                    max_depth=args.lean_search_max_depth,
                ),
                tactic_generator=generator,
                per_tactic_timeout_seconds=args.lean_search_per_tactic_timeout,
            )
            updates["formal_enabled"] = True
        elif args.mode == "agent" and args.llm_formal:
            prover = LLMFormalProver(llm_provider)
            updates["formal_enabled"] = True
    if updates:
        config = config.model_copy(update=updates)

    persistent_memory_enabled = (
        config.strategy_memory_enabled and config.strategy_memory_path != ":memory:"
    ) or (
        config.negative_knowledge_enabled and config.negative_knowledge_path != ":memory:"
    ) or (
        config.personal_mathlib_enabled and config.personal_mathlib_path != ":memory:"
    )
    if (
        args.mode == "agent"
        and args.attempts > 1
        and persistent_memory_enabled
        and not args.allow_shared_memory_across_attempts
    ):
        parser.error(
            "Repeated attempts with persistent memory are not isolated. Use :memory:, separate "
            "processes/paths, or explicitly pass --allow-shared-memory-across-attempts."
        )

    integrity_ok, missing_profile_components = profile_integrity(config)
    active_components = active_architecture_components(config)
    run_configuration = {
        "architecture_profile": config.architecture_profile,
        "profile_integrity": integrity_ok,
        "missing_profile_components": missing_profile_components,
        "active_architecture_components": active_components,
        "state_dir": str(state_dir),
        "shared_memory_across_cases": persistent_memory_enabled,
        "agent_config": config.model_dump(mode="json"),
        "attempts_per_case": args.attempts,
        "shared_memory_across_attempts": bool(
            persistent_memory_enabled and args.allow_shared_memory_across_attempts
        ),
        "llm_provider": args.llm_provider,
        "llm_model": getattr(llm_provider, "model", None),
        "llm_base_url": getattr(llm_provider, "base_url", None),
        "llm_thinking_mode": getattr(llm_provider, "thinking_mode", None),
        "llm_reasoning_effort": getattr(llm_provider, "reasoning_effort", None),
        "llm_json_mode": getattr(llm_provider, "json_mode", None),
        # Backward-compatible report fields retained for v0.6 consumers.
        "deepseek_thinking_mode": getattr(llm_provider, "thinking_mode", None),
        "deepseek_reasoning_effort": getattr(llm_provider, "reasoning_effort", None),
        "deepseek_json_mode": getattr(llm_provider, "json_mode", None),
        "benchmark_mode": args.mode,
        "formal_candidate_source": (
            "lean_tactic_search"
            if args.lean_proof_search
            else ("llm" if (args.llm_formal or args.mode == "raw-formal") else "none")
        ),
        "lean_command": args.lean_command if formal_requested else None,
        "lean_project_dir": str(args.lean_project_dir) if args.lean_project_dir else None,
    }

    try:
        attempt_runner = (
            RawFormalAttemptRunner(
                llm_provider,
                checker,
                timeout_seconds=config.formal_tool_timeout_seconds,
                formal_cost_units=config.formal_cost_units,
            )
            if args.mode == "raw-formal" and llm_provider is not None and checker is not None
            else None
        )
        runner = BenchmarkRunner(
            lambda: MathResearchAgent(
                config=config,
                llm_provider=llm_provider,
                formal_prover=prover,
                lean_checker=checker,
            ),
            benchmark_name=args.name,
            attempts_per_case=args.attempts,
            run_configuration=run_configuration,
            attempt_runner=attempt_runner,
            mode=args.mode,
            capture_agent_reports=not args.no_agent_reports,
        )
        report = runner.run(load_benchmark_jsonl(args.manifest))
        case_report_dir = args.case_report_dir
        if case_report_dir is None and not args.no_agent_reports:
            case_report_dir = args.json.parent / f"{args.json.stem}_cases"
        write_benchmark_report(
            report,
            json_path=args.json,
            markdown_path=args.markdown,
            case_report_dir=case_report_dir,
        )
        print(f"Wrote {args.json} and {args.markdown}")
        if case_report_dir is not None:
            print(f"Wrote per-case reports to {case_report_dir}")
    finally:
        close_llm_provider(llm_provider)


if __name__ == "__main__":
    main()
