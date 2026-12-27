from __future__ import annotations

from collections.abc import Sequence

from math_research_agent.core.schemas import (
    CriticReport,
    Hypothesis,
    ProblemSpec,
    ProblemTaskKind,
)
from math_research_agent.llm.prompts import (
    hypothesis_generation_prompt,
    hypothesis_repair_prompt,
    hypothesis_revision_prompt,
)
from math_research_agent.llm.provider import LLMProvider
from math_research_agent.llm.schemas import (
    HypothesisGenerationContext,
    HypothesisProposal,
    HypothesisProposalBatch,
    StructuredCandidateProposal,
    StructuredHypothesisBatch,
    structured_hypothesis_batch_model,
)
from math_research_agent.llm.sync import run_sync
from math_research_agent.research.candidate_synthesis import (
    CandidateValidationError,
    CandidateValidator,
    DeterministicCandidateSynthesizer,
)
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser, ParsedClaim
from math_research_agent.research.candidate_identity import (
    candidate_identity_for_typed_candidate,
    merge_semantic_hypotheses,
    problem_identity,
)
from math_research_agent.research.typed_candidate import typed_candidate_integrity_digest
from math_research_agent.research.tool_routing import route_tools_for_problem


class HypothesisEngine:
    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        *,
        llm_enabled: bool = False,
        min_candidates: int = 3,
        max_candidates: int = 5,
        claim_parser: ClaimParser | None = None,
        candidate_validator: CandidateValidator | None = None,
        deterministic_synthesizer: DeterministicCandidateSynthesizer | None = None,
    ) -> None:
        if not 1 <= min_candidates <= max_candidates <= 5:
            raise ValueError("Candidate bounds must satisfy 1 <= min <= max <= 5.")
        self.llm_provider = llm_provider
        self.llm_enabled = llm_enabled
        self.min_candidates = min_candidates
        self.max_candidates = max_candidates
        self.claim_parser = claim_parser or ClaimParser()
        self.candidate_validator = candidate_validator or CandidateValidator()
        self.deterministic_synthesizer = (
            deterministic_synthesizer or DeterministicCandidateSynthesizer()
        )
        self.llm_calls = 0
        self.last_llm_error: str | None = None
        self.last_validation_errors: list[str] = []

    def generate(
        self,
        problem: ProblemSpec,
        *,
        context: HypothesisGenerationContext | None = None,
        first_id: int = 1,
        source: str = "llm",
        allow_repair: bool = True,
    ) -> list[Hypothesis]:
        self.last_validation_errors = []
        rejected_batch: StructuredHypothesisBatch | None = None
        if self.llm_enabled and self.llm_provider is not None:
            self.llm_calls += 1
            try:
                prompt = hypothesis_generation_prompt(
                    problem,
                    minimum=self.min_candidates,
                    maximum=self.max_candidates,
                    context=context,
                )
                if self._requires_concrete_answer(problem):
                    structured_batch_model = structured_hypothesis_batch_model(
                        problem.task_kind
                    )
                    structured_batch = run_sync(
                        self.llm_provider.complete_json(
                            prompt,
                            structured_batch_model,
                        )
                    )
                    rejected_batch = structured_batch
                    batch, structured_candidates = _legacy_batch_from_structured(
                        structured_batch
                    )
                    return self._validated_hypotheses(
                        problem,
                        batch,
                        first_id=first_id,
                        source=source,
                        require_minimum=self.min_candidates,
                        context=context,
                        structured_candidates=structured_candidates,
                        allow_legacy_text=False,
                    )
                batch = run_sync(
                    self.llm_provider.complete_json(prompt, HypothesisProposalBatch)
                )
                return self._validated_hypotheses(
                    problem,
                    batch,
                    first_id=first_id,
                    source=source,
                    require_minimum=self.min_candidates,
                    context=context,
                )
            except CandidateValidationError as exc:
                self.last_validation_errors = list(exc.errors)
                self.last_llm_error = str(exc)
            except Exception as exc:
                self.last_llm_error = str(exc)

            if (
                allow_repair
                and self._requires_concrete_answer(problem)
                and rejected_batch is not None
            ):
                repaired = self._repair_candidates(
                    problem,
                    rejected_batch,
                    context=context,
                    first_id=first_id,
                    source=f"{source}_contract_repair",
                )
                if repaired:
                    return repaired

        deterministic = self._generate_deterministic(
            problem,
            first_id=first_id,
            source="deterministic_candidate_synthesis",
            context=context,
        )
        if deterministic:
            return deterministic
        if context is not None:
            return [self._generate_rule_based_variant(problem, context, first_id)]
        return self._generate_rule_based(problem, first_id=first_id)

    def revise(
        self,
        problem: ProblemSpec,
        hypotheses: Sequence[Hypothesis],
        critic_report: CriticReport,
        *,
        iteration: int,
        first_id: int,
        context: HypothesisGenerationContext | None = None,
    ) -> list[Hypothesis]:
        """Generate validated revisions; invalid synthesis answers trigger contract repair."""
        if not self.llm_enabled or self.llm_provider is None:
            return self._generate_deterministic(
                problem,
                first_id=first_id,
                source="deterministic_revision",
                context=context,
            )
        blocking_ids = {
            issue.hypothesis_id
            for issue in critic_report.issues
            if issue.blocking and issue.hypothesis_id is not None
        }
        relevant = [
            hypothesis
            for hypothesis in hypotheses
            if not blocking_ids or hypothesis.id in blocking_ids
        ]
        self.llm_calls += 1
        batch: StructuredHypothesisBatch | None = None
        try:
            prompt = hypothesis_revision_prompt(
                problem,
                relevant,
                critic_report,
                iteration=iteration,
                maximum=self.max_candidates,
                context=context,
            )
            if self._requires_concrete_answer(problem):
                structured_batch_model = structured_hypothesis_batch_model(
                    problem.task_kind
                )
                batch = run_sync(
                    self.llm_provider.complete_json(
                        prompt,
                        structured_batch_model,
                    )
                )
                legacy_batch, structured_candidates = _legacy_batch_from_structured(batch)
                revised = self._validated_hypotheses(
                    problem,
                    legacy_batch,
                    first_id=first_id,
                    source="llm_revision",
                    require_minimum=1,
                    context=context,
                    structured_candidates=structured_candidates,
                    allow_legacy_text=False,
                )
            else:
                legacy_batch = run_sync(
                    self.llm_provider.complete_json(prompt, HypothesisProposalBatch)
                )
                revised = self._validated_hypotheses(
                    problem,
                    legacy_batch,
                    first_id=first_id,
                    source="llm_revision",
                    require_minimum=1,
                    context=context,
                )
        except CandidateValidationError as exc:
            self.last_validation_errors = list(exc.errors)
            self.last_llm_error = str(exc)
            revised = self._repair_candidates(
                problem,
                batch,
                context=context,
                first_id=first_id,
                source="llm_revision_contract_repair",
            ) if batch is not None else []
        except Exception as exc:
            self.last_llm_error = str(exc)
            revised = []

        if not revised:
            revised = self._generate_deterministic(
                problem,
                first_id=first_id,
                source="deterministic_revision",
                context=context,
            )
        predecessor_ids = [hypothesis.id for hypothesis in relevant]
        for hypothesis in revised:
            hypothesis.metadata["revision_iteration"] = iteration
            hypothesis.metadata["revises_hypothesis_ids"] = predecessor_ids
            hypothesis.metadata["critic_report_id"] = critic_report.id
        return revised

    def _repair_candidates(
        self,
        problem: ProblemSpec,
        rejected_batch: StructuredHypothesisBatch | None,
        *,
        context: HypothesisGenerationContext | None,
        first_id: int,
        source: str,
    ) -> list[Hypothesis]:
        if rejected_batch is None or self.llm_provider is None:
            return []
        self.llm_calls += 1
        try:
            structured_batch_model = structured_hypothesis_batch_model(problem.task_kind)
            repaired_batch = run_sync(
                self.llm_provider.complete_json(
                    hypothesis_repair_prompt(
                        problem,
                        rejected_batch.model_dump(mode="json"),
                        self.last_validation_errors or ["candidate_not_executable"],
                        maximum=self.max_candidates,
                        context=context,
                    ),
                    structured_batch_model,
                )
            )
            legacy_batch, structured_candidates = _legacy_batch_from_structured(repaired_batch)
            return self._validated_hypotheses(
                problem,
                legacy_batch,
                first_id=first_id,
                source=source,
                require_minimum=1,
                context=context,
                structured_candidates=structured_candidates,
                allow_legacy_text=False,
            )
        except CandidateValidationError as exc:
            self.last_validation_errors.extend(exc.errors)
            self.last_llm_error = str(exc)
        except Exception as exc:
            self.last_llm_error = str(exc)
        return []

    def _validated_hypotheses(
        self,
        problem: ProblemSpec,
        batch: HypothesisProposalBatch,
        *,
        first_id: int,
        source: str,
        require_minimum: int,
        context: HypothesisGenerationContext | None,
        structured_candidates: Sequence[StructuredCandidateProposal | None] | None = None,
        allow_legacy_text: bool = True,
    ) -> list[Hypothesis]:
        proposals = batch.hypotheses[: self.max_candidates]
        aligned_structured = list(structured_candidates or [None] * len(proposals))[: len(proposals)]
        if len(aligned_structured) != len(proposals):
            raise ValueError("Structured candidate alignment mismatch.")
        effective_requirement = (
            1 if self._requires_concrete_answer(problem) else require_minimum
        )
        if len(proposals) < min(require_minimum, effective_requirement):
            raise ValueError(
                f"Expected at least {require_minimum} hypotheses, got {len(proposals)}."
            )
        hypotheses: list[Hypothesis] = []
        by_claim_key: dict[tuple[object, ...], Hypothesis] = {}
        next_id = first_id
        validation_errors: list[str] = []
        for index, (proposal, structured_candidate) in enumerate(
            zip(proposals, aligned_structured, strict=True)
        ):
            try:
                admission = self.candidate_validator.admit(
                    problem,
                    proposal,
                    structured_candidate=structured_candidate,
                    allow_legacy_text=allow_legacy_text,
                )
                typed_candidate = admission.typed_candidate
            except CandidateValidationError as exc:
                validation_errors.extend(
                    f"candidate[{index}]:{error}" for error in exc.errors
                )
                continue

            parsed_claim = self.claim_parser.parse(admission.claim)
            if self._requires_concrete_answer(problem):
                if typed_candidate is None:
                    validation_errors.append(
                        f"candidate[{index}]:typed_candidate_missing_after_validation"
                    )
                    continue
                candidate_key, candidate_payload = candidate_identity_for_typed_candidate(
                    typed_candidate
                )
                claim_key = ("semantic_candidate", candidate_key)
            else:
                claim_key = _parsed_claim_key(parsed_claim, proposal.claim)
                candidate_key = ""
                candidate_payload = {}
            tool_route = route_tools_for_problem(problem, proposal.tests_to_run)
            tests = list(tool_route.selected)
            canonical_obligations = (
                list(problem.research_contract.required_obligations)
                if self._requires_concrete_answer(problem)
                and problem.research_contract is not None
                else list(proposal.proof_obligations)
            )
            proposed_extra_obligations = sorted(
                set(proposal.proof_obligations) - set(canonical_obligations)
            )
            proposed_missing_obligations = sorted(
                set(canonical_obligations) - set(proposal.proof_obligations)
            )
            existing = by_claim_key.get(claim_key)
            if existing is not None:
                duplicate = Hypothesis.model_validate(
                    {
                        "id": f"H{next_id}",
                        "claim": admission.claim,
                        "candidate_answer": admission.candidate_answer,
                        "candidate_kind": admission.candidate_kind,
                        "proof_obligations": canonical_obligations,
                        "witness": proposal.witness,
                        "domain": problem.domain,
                        "assumptions": proposal.assumptions,
                        "expected_consequences": proposal.expected_consequences,
                        "proposed_proof_route": proposal.proposed_proof_route,
                        "tests_to_run": tests,
                        "metadata": {
                            "source": source,
                            "swarm_agent_id": context.agent_id if context is not None else None,
                            "swarm_role": context.role if context is not None else None,
                            "candidate_identity": candidate_key,
                            "candidate_identity_payload": candidate_payload,
                            "typed_candidate": (
                                typed_candidate.model_dump(mode="json")
                                if typed_candidate is not None
                                else None
                            ),
                            "typed_candidate_integrity_digest": (
                                typed_candidate_integrity_digest(typed_candidate)
                                if typed_candidate is not None
                                else None
                            ),
                            "candidate_admission_mode": admission.source_mode,
                            "candidate_admission_diagnostics": list(admission.diagnostics),
                            "original_proposed_claim": proposal.claim,
                            "structured_candidate_proposal": (
                                structured_candidate.model_dump(mode="json")
                                if structured_candidate is not None
                                else None
                            ),
                            "proposed_extra_obligations": proposed_extra_obligations,
                            "proposed_missing_obligations": proposed_missing_obligations,
                        },
                    }
                )
                merge_semantic_hypotheses(existing, duplicate)
                continue

            metadata = {
                "source": source,
                "problem_domain": problem.domain.value,
                "problem_task_kind": problem.task_kind.value,
                "original_problem": problem.original_text,
                "semantic_conventions": problem.semantic_conventions.model_dump(mode="json"),
                "problem_identity": problem_identity(problem),
                "research_contract": (
                    problem.research_contract.model_dump(mode="json")
                    if problem.research_contract is not None
                    else None
                ),
                "parsed_claim": parsed_claim.model_dump(mode="json"),
                "structured_candidate": dict(admission.structured_data),
                "typed_candidate": (
                    typed_candidate.model_dump(mode="json")
                    if typed_candidate is not None
                    else None
                ),
                "typed_candidate_integrity_digest": (
                    typed_candidate_integrity_digest(typed_candidate)
                    if typed_candidate is not None
                    else None
                ),
                "candidate_executable": (
                    typed_candidate is not None
                    if self._requires_concrete_answer(problem)
                    else parsed_claim.kind != ClaimKind.UNKNOWN
                ),
                "candidate_validation_errors": [],
                "candidate_admission_mode": admission.source_mode,
                "candidate_admission_diagnostics": list(admission.diagnostics),
                "original_proposed_claim": proposal.claim,
                "structured_candidate_proposal": (
                    structured_candidate.model_dump(mode="json")
                    if structured_candidate is not None
                    else None
                ),
                "proposed_extra_obligations": proposed_extra_obligations,
                "proposed_missing_obligations": proposed_missing_obligations,
                **(
                    {
                        "candidate_identity": candidate_key,
                        "candidate_identity_payload": candidate_payload,
                    }
                    if candidate_key
                    else {}
                ),
                "tool_route": {
                    "reason": tool_route.reason,
                    "requested": list(tool_route.requested),
                    "selected": list(tool_route.selected),
                    "rejected_incompatible": list(tool_route.rejected_incompatible),
                },
            }
            if context is not None:
                metadata.update(
                    {
                        "swarm_agent_id": context.agent_id,
                        "swarm_role": context.role,
                        "swarm_focus": context.focus,
                        "memory_hint_ids": [hint.memory_id for hint in context.memory_hints],
                        "failure_pattern_ids": [
                            hint.pattern_id for hint in context.negative_hints
                        ],
                        "memory_is_evidence": False,
                        "negative_memory_is_evidence": False,
                    }
                )
            payload = {
                "id": f"H{next_id}",
                "claim": admission.claim,
                "candidate_answer": admission.candidate_answer,
                "candidate_kind": admission.candidate_kind,
                "proof_obligations": canonical_obligations,
                "witness": proposal.witness,
                "domain": problem.domain,
                "assumptions": proposal.assumptions,
                "expected_consequences": proposal.expected_consequences,
                "proposed_proof_route": proposal.proposed_proof_route,
                "tests_to_run": tests,
                "metadata": metadata,
            }
            hypothesis = Hypothesis.model_validate(payload)
            hypotheses.append(hypothesis)
            by_claim_key[claim_key] = hypothesis
            next_id += 1

        # Multiple LLM proposals may intentionally collapse to one canonical mathematical
        # candidate.  The minimum applies before semantic deduplication, never after it.
        effective_minimum = 1
        if len(hypotheses) < effective_minimum:
            validation_errors.append(
                f"executable_candidates={len(hypotheses)};required={effective_minimum}"
            )
            raise CandidateValidationError(validation_errors)
        self.last_validation_errors = validation_errors
        if validation_errors:
            for hypothesis in hypotheses:
                hypothesis.metadata["batch_validation_errors"] = list(validation_errors)
        return hypotheses

    def _generate_deterministic(
        self,
        problem: ProblemSpec,
        *,
        first_id: int,
        source: str,
        context: HypothesisGenerationContext | None,
    ) -> list[Hypothesis]:
        proposals = self.deterministic_synthesizer.generate(problem)
        if not proposals:
            return []
        return self._validated_hypotheses(
            problem,
            HypothesisProposalBatch(hypotheses=proposals[: self.max_candidates]),
            first_id=first_id,
            source=source,
            require_minimum=1,
            context=context,
        )

    def _generate_rule_based(self, problem: ProblemSpec, *, first_id: int = 1) -> list[Hypothesis]:
        if self._requires_concrete_answer(problem):
            return [self._non_executable_hypothesis(problem, first_id=first_id)]
        parsed_claim = self.claim_parser.parse(problem.target_claim)
        return [
            Hypothesis(
                id=f"H{first_id}",
                claim=problem.target_claim,
                domain=problem.domain,
                assumptions=problem.assumptions,
                expected_consequences=self._expected_consequences(parsed_claim),
                proposed_proof_route=self._proof_route(parsed_claim),
                tests_to_run=self._tests_to_run(problem),
                metadata={
                    "source": "hypothesis_engine",
                    "problem_domain": problem.domain.value,
                    "problem_task_kind": problem.task_kind.value,
                    "original_problem": problem.original_text,
                    "semantic_conventions": problem.semantic_conventions.model_dump(mode="json"),
                    "problem_identity": problem_identity(problem),
                    "research_contract": (
                        problem.research_contract.model_dump(mode="json")
                        if problem.research_contract is not None
                        else None
                    ),
                    "parsed_claim": parsed_claim.model_dump(mode="json"),
                    "candidate_executable": parsed_claim.kind != ClaimKind.UNKNOWN,
                },
            )
        ]

    def _generate_rule_based_variant(
        self,
        problem: ProblemSpec,
        context: HypothesisGenerationContext,
        first_id: int,
    ) -> Hypothesis:
        deterministic = self._generate_deterministic(
            problem,
            first_id=first_id,
            source="swarm_deterministic_fallback",
            context=context,
        )
        if deterministic:
            return deterministic[0]
        if self._requires_concrete_answer(problem):
            hypothesis = self._non_executable_hypothesis(problem, first_id=first_id)
            hypothesis.metadata.update(
                {
                    "swarm_agent_id": context.agent_id,
                    "swarm_role": context.role,
                    "swarm_focus": context.focus,
                }
            )
            return hypothesis
        parsed_claim = self.claim_parser.parse(problem.target_claim)
        available = self._tests_to_run(problem)
        role_preferences = {
            "falsifier": ["counterexample_search", "bounded_integer_testing"],
            "symbolic": ["symbolic_factorization", "algebra_solve", "inequality_rewrite"],
            "formalizer": ["formal_proof"],
            "case_splitter": ["bounded_integer_testing", "symbolic_factorization"],
            "memory_analyst": [
                "symbolic_factorization",
                "counterexample_search",
                "bounded_integer_testing",
            ],
            "direct": available,
        }
        preferred = role_preferences.get(context.role, available)
        tests = [test for test in preferred if test in available] or available
        routes = {
            "falsifier": "Try to falsify the claim first; retain it only if checks survive.",
            "symbolic": "Seek a symbolic identity or reduction without calling it formal proof.",
            "formalizer": "Translate the exact claim and request a Lean-checked candidate.",
            "case_splitter": "Partition the claim into exhaustive structural or residue cases.",
            "memory_analyst": "Adapt a recalled tactic as a proposal and re-verify it here.",
            "direct": self._proof_route(parsed_claim),
        }
        return Hypothesis.model_validate(
            {
                "id": f"H{first_id}",
                "claim": problem.target_claim,
                "domain": problem.domain,
                "assumptions": problem.assumptions,
                "expected_consequences": self._expected_consequences(parsed_claim),
                "proposed_proof_route": routes.get(context.role, context.focus),
                "tests_to_run": tests,
                "metadata": {
                    "source": "swarm_deterministic_fallback",
                    "problem_domain": problem.domain.value,
                    "problem_task_kind": problem.task_kind.value,
                    "original_problem": problem.original_text,
                    "semantic_conventions": problem.semantic_conventions.model_dump(mode="json"),
                    "problem_identity": problem_identity(problem),
                    "research_contract": (
                        problem.research_contract.model_dump(mode="json")
                        if problem.research_contract is not None
                        else None
                    ),
                    "parsed_claim": parsed_claim.model_dump(mode="json"),
                    "candidate_executable": parsed_claim.kind != ClaimKind.UNKNOWN,
                    "swarm_agent_id": context.agent_id,
                    "swarm_role": context.role,
                    "swarm_focus": context.focus,
                    "memory_hint_ids": [hint.memory_id for hint in context.memory_hints],
                    "failure_pattern_ids": [hint.pattern_id for hint in context.negative_hints],
                    "memory_is_evidence": False,
                    "negative_memory_is_evidence": False,
                },
            }
        )

    def _non_executable_hypothesis(self, problem: ProblemSpec, *, first_id: int) -> Hypothesis:
        return Hypothesis(
            id=f"H{first_id}",
            claim="No concrete answer candidate was generated for the synthesis task.",
            domain=problem.domain,
            assumptions=problem.assumptions,
            expected_consequences=[],
            proposed_proof_route="Generate an explicit answer candidate before verification.",
            tests_to_run=[],
            proof_obligations=(
                list(problem.research_contract.required_obligations)
                if problem.research_contract is not None
                else []
            ),
            metadata={
                "source": "non_executable_fallback",
                "problem_domain": problem.domain.value,
                "problem_task_kind": problem.task_kind.value,
                "original_problem": problem.original_text,
                "semantic_conventions": problem.semantic_conventions.model_dump(mode="json"),
                "problem_identity": problem_identity(problem),
                "research_contract": (
                    problem.research_contract.model_dump(mode="json")
                    if problem.research_contract is not None
                    else None
                ),
                "parsed_claim": self.claim_parser.parse(
                    "No concrete answer candidate was generated"
                ).model_dump(mode="json"),
                "candidate_executable": False,
                "candidate_validation_errors": self.last_validation_errors
                or ["missing_concrete_answer_candidate"],
            },
        )

    def _expected_consequences(self, parsed_claim: ParsedClaim) -> list[str]:
        if parsed_claim.kind == ClaimKind.DIVISIBILITY:
            return [
                f"For tested integers {parsed_claim.variables[0]}, "
                f"{parsed_claim.expression} modulo {parsed_claim.modulus} is 0."
            ]
        if parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
            return ["A valid counterexample must satisfy the premise and violate the conclusion."]
        if parsed_claim.kind == ClaimKind.POLYNOMIAL_EQUATION:
            return ["Substituting each reported solution should make the equation equal 0."]
        if parsed_claim.kind == ClaimKind.INEQUALITY:
            return ["The inequality should rewrite to a nonnegative square."]
        return ["The claim should survive deterministic checks matched to its domain."]

    def _proof_route(self, parsed_claim: ParsedClaim) -> str:
        if parsed_claim.kind == ClaimKind.DIVISIBILITY:
            return "Use bounded tests and symbolic factorization to support divisibility."
        if parsed_claim.kind == ClaimKind.PRIMALITY_UNIVERSAL:
            return "Search for a premise-satisfying value that violates the conclusion."
        if parsed_claim.kind == ClaimKind.POLYNOMIAL_EQUATION:
            return "Use symbolic algebra to solve the univariate polynomial equation."
        if parsed_claim.kind == ClaimKind.INEQUALITY:
            return "Rewrite the inequality as a square and check nonnegativity."
        return "Use deterministic checks first, then report only the verified level of support."

    def _tests_to_run(self, problem: ProblemSpec) -> list[str]:
        if self._requires_concrete_answer(problem):
            return ["candidate_falsification", "candidate_symbolic_check"]
        tests: list[str] = []
        if "brute_force" in problem.recommended_tools:
            tests.append("bounded_integer_testing")
        if "counterexample_search" in problem.recommended_tools:
            tests.append("counterexample_search")
        if "symbolic" in problem.recommended_tools:
            tests.append("symbolic_factorization")
        if "algebra_solve" in problem.recommended_tools:
            tests.append("algebra_solve")
        if "inequality_rewrite" in problem.recommended_tools:
            tests.append("inequality_rewrite")
        if "formal_proof" in problem.recommended_tools:
            tests.append("formal_proof")
        return tests

    def _normalized_tests(self, problem: ProblemSpec, requested: list[str]) -> list[str]:
        return list(route_tools_for_problem(problem, requested).selected)

    @staticmethod
    def _requires_concrete_answer(problem: ProblemSpec) -> bool:
        return bool(
            problem.research_contract is not None
            and problem.research_contract.requires_concrete_answer
        )


def _legacy_batch_from_structured(
    batch: StructuredHypothesisBatch,
) -> tuple[HypothesisProposalBatch, list[StructuredCandidateProposal]]:
    proposals: list[HypothesisProposal] = []
    structured_candidates: list[StructuredCandidateProposal] = []
    for item in batch.hypotheses:
        proposals.append(
            HypothesisProposal(
                claim=item.claim,
                proof_obligations=list(item.proof_obligations),
                witness=item.candidate.witness,
                assumptions=list(item.assumptions),
                expected_consequences=list(item.expected_consequences),
                proposed_proof_route=item.proposed_proof_route,
                tests_to_run=list(item.tests_to_run),
            )
        )
        structured_candidates.append(item.candidate)
    return HypothesisProposalBatch(hypotheses=proposals), structured_candidates


def _parsed_claim_key(parsed_claim: ParsedClaim, raw_claim: str) -> tuple[object, ...]:
    if parsed_claim.kind != ClaimKind.UNKNOWN:
        return (
            parsed_claim.kind.value,
            tuple(parsed_claim.variables),
            parsed_claim.domain,
            parsed_claim.quantifier.value,
            parsed_claim.expression,
            parsed_claim.lhs,
            parsed_claim.rhs,
            parsed_claim.modulus,
            parsed_claim.predicate,
            parsed_claim.premise,
            parsed_claim.conclusion,
        )
    return ("raw", " ".join(raw_claim.lower().split()).rstrip("."))
