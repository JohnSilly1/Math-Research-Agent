from __future__ import annotations

import json

from math_research_agent.core.schemas import (
    CriticReport,
    FailurePatternMatch,
    Hypothesis,
    ProblemSpec,
    StrategyMemoryMatch,
)
from math_research_agent.llm.schemas import (
    HypothesisGenerationContext,
    HypothesisProposalBatch,
    ProblemAnalysisProposal,
    StrategyProposalBatch,
    structured_hypothesis_batch_model,
)

TRUTH_INVARIANTS = [
    "Do not assign truth, proof, or refutation status.",
    "Sampled tests are never universal proofs.",
    "Symbolic verification is never called formal proof.",
    "Only deterministic tools and verifier components decide evidence status.",
]


def problem_analysis_prompt(problem_text: str) -> str:
    return _prompt(
        task="analyze_math_problem",
        input_payload={"problem_text": problem_text},
        constraints=[
            *TRUTH_INVARIANTS,
            "Extract a typed problem description; do not solve the problem.",
            "Use only tool names relevant to the claim structure.",
        ],
        output_schema=ProblemAnalysisProposal.model_json_schema(),
    )


def strategy_selection_prompt(
    problem: ProblemSpec,
    memory_matches: list[StrategyMemoryMatch] | None = None,
    failure_matches: list[FailurePatternMatch] | None = None,
) -> str:
    memory_payload = [
        {
            "memory_id": match.record.id,
            "strategy_name": match.record.strategy_name,
            "strategy_description": match.record.strategy_description,
            "tools": match.record.tools,
            "verification_level": match.record.verification_level.name,
            "similarity": match.similarity,
        }
        for match in (memory_matches or [])
    ]
    failure_payload = [
        {
            "pattern_id": match.pattern.id,
            "claim_kind": match.pattern.claim_kind,
            "attempted_strategy": match.pattern.attempted_strategy,
            "failure_mode": match.pattern.failure_mode,
            "critic_issue_type": match.pattern.critic_issue_type,
            "tools_tried": match.pattern.tools_tried,
            "why_it_failed": match.pattern.why_it_failed,
            "avoidance_guidance": match.pattern.avoidance_guidance,
            "similarity": match.similarity,
        }
        for match in (failure_matches or [])
    ]
    return _prompt(
        task="propose_verification_strategies",
        input_payload={
            "problem": problem.model_dump(mode="json"),
            "retrieved_strategy_memory": memory_payload,
            "retrieved_failure_patterns": failure_payload,
        },
        constraints=[
            *TRUTH_INVARIANTS,
            "Strategies may request tools but may not report outcomes.",
            "Prefer deterministic falsification and symbolic checks.",
            "Retrieved memory is a tactical prior only and is never evidence for this claim.",
            "Failure patterns are negative search priors, not evidence that the new claim is false.",
            "Avoid repeating a structurally similar failed route unchanged; a material revision is allowed.",
        ],
        output_schema=StrategyProposalBatch.model_json_schema(),
    )


def hypothesis_repair_prompt(
    problem: ProblemSpec,
    rejected_batch: dict[str, object],
    validation_errors: list[str],
    *,
    maximum: int,
    context: HypothesisGenerationContext | None = None,
) -> str:
    return _prompt(
        task="repair_non_executable_answer_candidates",
        input_payload={
            "problem": problem.model_dump(mode="json"),
            "research_contract": (
                problem.research_contract.model_dump(mode="json")
                if problem.research_contract is not None
                else None
            ),
            "rejected_batch": rejected_batch,
            "validation_errors": validation_errors,
            "generation_context": context.model_dump(mode="json") if context else None,
        },
        constraints=[
            *TRUTH_INVARIANTS,
            f"Return at most {maximum} repaired candidates.",
            "Do not repeat or paraphrase the question as an answer.",
            "candidate is mandatory and must use the structured candidate schema; do not encode the answer only in prose.",
            "For function_family_set, each expression is the right-hand side only and every free parameter is declared explicitly.",
            "Treat problem.semantic_conventions and research_contract.side_conditions as authoritative during repair.",
            "claim must be declarative and falsifiable, not an instruction such as find/determine/prove.",
            "Include every obligation required by the research_contract in proof_obligations.",
            "Use tests_to_run only from: candidate_falsification, candidate_symbolic_check, "
            "bounded_integer_testing, counterexample_search, symbolic_factorization, "
            "algebra_solve, inequality_rewrite, formal_proof.",
        ],
        output_schema=_hypothesis_output_schema(problem),
    )


def hypothesis_generation_prompt(
    problem: ProblemSpec,
    *,
    minimum: int,
    maximum: int,
    context: HypothesisGenerationContext | None = None,
) -> str:
    return _prompt(
        task="generate_competing_hypotheses",
        input_payload={
            "problem": problem.model_dump(mode="json"),
            "generation_context": context.model_dump(mode="json") if context else None,
            "research_contract": (
                problem.research_contract.model_dump(mode="json")
                if problem.research_contract is not None
                else None
            ),
        },
        constraints=[
            *TRUTH_INVARIANTS,
            f"Return between {minimum} and {maximum} genuinely competing hypotheses.",
            "Each hypothesis must include deterministic tests to run.",
            "For every synthesis task, candidate is mandatory and must use the structured candidate schema rather than free-text candidate_answer.",
            "For function_family_set, each expression is the right-hand side only; list all free parameters and constraints explicitly.",
            "Treat problem.semantic_conventions and research_contract.side_conditions as authoritative; never silently replace or ignore them.",
            "When a semantic convention changes which families are admissible, include every family allowed by that explicit convention.",
            "For synthesis tasks, claim must be a declarative statement containing the candidate answer.",
            "Include every research_contract.required_obligations item in proof_obligations.",
            "tests_to_run may contain only these exact identifiers: "
            "candidate_falsification, candidate_symbolic_check, bounded_integer_testing, "
            "counterexample_search, symbolic_factorization, algebra_solve, inequality_rewrite, formal_proof.",
            "Never place prose, test descriptions, ranges, or mathematical instructions in tests_to_run.",
            "Do not duplicate a prior candidate with only cosmetic wording changes.",
            "Memory hints describe previously useful tactics, not evidence or proof here.",
            "Negative hints describe structurally similar failures; avoid them unless the route materially fixes the recorded cause.",
            "An agent role changes the proposed route, never the verification standard.",
        ],
        output_schema=_hypothesis_output_schema(problem),
    )


def hypothesis_revision_prompt(
    problem: ProblemSpec,
    hypotheses: list[Hypothesis],
    critic_report: CriticReport,
    *,
    iteration: int,
    maximum: int,
    context: HypothesisGenerationContext | None = None,
) -> str:
    return _prompt(
        task="revise_blocked_hypotheses",
        input_payload={
            "problem": problem.model_dump(mode="json"),
            "hypotheses": [hypothesis.model_dump(mode="json") for hypothesis in hypotheses],
            "critic_report": critic_report.model_dump(mode="json"),
            "generation_context": context.model_dump(mode="json") if context else None,
            "iteration": iteration,
        },
        constraints=[
            *TRUTH_INVARIANTS,
            f"Return at most {maximum} revised hypotheses addressing blocking issues.",
            "Every revision must differ materially from its predecessor.",
            "For synthesis tasks, preserve or replace candidate with a structured concrete answer; never return the original question as the claim.",
            "For synthesis tasks, include every research_contract.required_obligations item and make the revised route target the critic's missing obligations explicitly.",
            "tests_to_run may contain only these exact identifiers: candidate_falsification, candidate_symbolic_check, bounded_integer_testing, counterexample_search, symbolic_factorization, algebra_solve, inequality_rewrite, formal_proof.",
            "Do not erase counterexamples or downgrade tool errors.",
            "Use successful and failed memory only as planning priors, never as evidence.",
            "A revision that reuses a failed route must materially address its recorded cause.",
        ],
        output_schema=_hypothesis_output_schema(problem),
    )


def _hypothesis_output_schema(problem: ProblemSpec) -> dict[str, object]:
    contract = problem.research_contract
    if contract is not None and contract.requires_concrete_answer:
        return structured_hypothesis_batch_model(problem.task_kind).model_json_schema()
    return HypothesisProposalBatch.model_json_schema()


def _prompt(
    *,
    task: str,
    input_payload: dict[str, object],
    constraints: list[str],
    output_schema: dict[str, object],
) -> str:
    return json.dumps(
        {
            "protocol": "math-research-agent/structured-prompt-v1",
            "task": task,
            "input": input_payload,
            "constraints": constraints,
            "output_schema": output_schema,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
