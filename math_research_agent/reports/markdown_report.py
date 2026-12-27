from __future__ import annotations

from math_research_agent.core.schemas import (
    ClaimVerdict,
    ExperimentStatus,
    FinalReport,
    HypothesisStatus,
    ProblemTaskKind,
    VerificationLevel,
)
from math_research_agent.core.task_state import TaskState
from math_research_agent.math_tools.counterexample_tool import is_any_trusted_counterexample
from math_research_agent.research.claim_parser import ParsedClaim, parsed_claim_from_metadata
from math_research_agent.research.obligation_evidence import (
    obligation_coverage_key,
    obligation_levels,
)


class MarkdownReportWriter:
    def build(self, state: TaskState) -> FinalReport:
        if state.problem_spec is None:
            raise ValueError("Cannot build a report before problem analysis.")

        verification_level = self._max_verification_level(state)
        claim_verdict = self._claim_verdict(state)
        final_answer = self._final_answer(state, claim_verdict)
        known_gaps = self._known_gaps(state, verification_level)
        (
            candidate_validity_confidence,
            answer_completeness_confidence,
            obligation_confidence,
        ) = self._evidence_confidence_profile(state)
        confidence = self._confidence_for_verdict(
            claim_verdict,
            verification_level,
            state,
            candidate_validity_confidence=candidate_validity_confidence,
        )

        report = FinalReport(
            original_problem=state.original_problem,
            problem_spec=state.problem_spec,
            strategies=state.strategies,
            hypotheses=state.hypotheses,
            experiments=state.experiment_results,
            critic_reports=state.critic_reports,
            iteration_records=state.iteration_records,
            competition_rounds=state.competition_rounds,
            memory_matches=state.memory_matches,
            failure_pattern_matches=state.failure_pattern_matches,
            budget_allocations=state.budget_allocations,
            compute_budget=state.compute_budget,
            swarm_summary=state.swarm_summary,
            proof_search_summary=state.proof_search_summary,
            proof_by_absence_summaries=state.proof_by_absence_summaries,
            run_metrics=state.run_metrics,
            claim_verdict=claim_verdict,
            verification_level=verification_level,
            final_answer=final_answer,
            known_gaps=known_gaps,
            confidence=confidence,
            candidate_validity_confidence=candidate_validity_confidence,
            answer_completeness_confidence=answer_completeness_confidence,
            obligation_confidence=obligation_confidence,
            markdown="",
        )
        report.markdown = self._render_markdown(report)
        return report

    def _render_markdown(self, report: FinalReport) -> str:
        lines: list[str] = [
            "# Math Research Agent Report",
            "",
            "## Original problem",
            report.original_problem,
            "",
            "## Parsed problem",
            f"- Domain: {report.problem_spec.domain.value}",
            f"- Task kind: {report.problem_spec.task_kind.value}",
            f"- Objects: {self._join_or_none(report.problem_spec.objects)}",
            f"- Assumptions: {self._join_or_none(report.problem_spec.assumptions)}",
            f"- Constraints: {self._join_or_none(report.problem_spec.constraints)}",
            f"- Target claim: {report.problem_spec.target_claim}",
            f"- Requested output: {report.problem_spec.requested_output}",
            f"- Recommended tools: {self._join_or_none(report.problem_spec.recommended_tools)}",
            f"- Candidate shape: {report.problem_spec.research_contract.candidate_shape if report.problem_spec.research_contract else 'None'}",
            f"- Required obligations: {self._join_or_none(report.problem_spec.research_contract.required_obligations) if report.problem_spec.research_contract else 'None'}",
            f"- Side-condition contract: {self._render_side_conditions(report.problem_spec)}",
            f"- Semantic conventions: {self._render_semantic_conventions(report.problem_spec)}",
            "",
            "## Strategies",
        ]
        lines.extend(
            f"- {strategy.id}: {strategy.name} ({', '.join(strategy.tools)})"
            for strategy in report.strategies
        )

        lines.extend(["", "## Hypotheses"])
        for hypothesis in report.hypotheses:
            lines.extend(
                [
                    f"- {hypothesis.id}: {hypothesis.claim}",
                    f"  - Status: {hypothesis.status.value}",
                    f"  - Evidence count: {hypothesis.evidence_count}",
                    f"  - Calibrated search confidence: {hypothesis.confidence:.3f}",
                    f"  - Score history: {hypothesis.score_history}",
                    f"  - Candidate answer: {hypothesis.candidate_answer or 'None'}",
                    f"  - Candidate executable: {str(hypothesis.metadata.get('candidate_executable', False)).lower()}",
                    f"  - Proof obligations: {hypothesis.proof_obligations or 'None'}",
                    f"  - Witness: {hypothesis.witness or 'None'}",
                ]
            )

        lines.extend(["", "## Hypothesis swarm"])
        if report.swarm_summary.enabled:
            lines.extend(
                [
                    f"- Requested agents: {report.swarm_summary.requested_agents}",
                    f"- Completed agents: {report.swarm_summary.completed_agents}",
                    f"- Generated candidates: {report.swarm_summary.generated_candidates}",
                    f"- Candidates after deduplication: "
                    f"{report.swarm_summary.deduplicated_candidates}",
                    f"- Wall time ms: {report.swarm_summary.wall_time_ms:.3f}",
                    f"- Nominal timeout seconds: {report.swarm_summary.timeout_seconds:.3f}",
                    f"- Deadline exceeded: {str(report.swarm_summary.deadline_exceeded).lower()}",
                    f"- Late results retained: {report.swarm_summary.late_completed_agents}",
                    f"- Background calls prevented: "
                    f"{str(report.swarm_summary.background_calls_prevented).lower()}",
                    f"- Max concurrent observed: "
                    f"{report.swarm_summary.max_concurrent_observed}",
                ]
            )
            for run in report.swarm_summary.agent_runs:
                lines.append(
                    f"- {run.agent_id} [{run.role}]: {run.status.value}; "
                    f"hypotheses={run.hypothesis_ids}; error={run.error or 'None'}"
                )
                if run.validation_errors:
                    lines.append(
                        "  - Candidate admission rejections: "
                        + "; ".join(run.validation_errors)
                    )
                for diagnostic in run.llm_diagnostics:
                    lines.append(
                        "  - LLM diagnostic: "
                        f"answer_source={diagnostic.get('answer_source')}; "
                        f"finish_reason={diagnostic.get('finish_reason')}; "
                        f"content_chars={diagnostic.get('content_chars')}; "
                        f"reasoning_chars={diagnostic.get('reasoning_chars')}; "
                        f"token_exhausted={str(diagnostic.get('token_exhausted')).lower()}; "
                        f"contract_validated="
                        f"{str(diagnostic.get('contract_validated')).lower()}; "
                        f"total_tokens={diagnostic.get('total_tokens')}; "
                        f"request_policy={diagnostic.get('request_policy')}; "
                        f"reasoning_effort_used={diagnostic.get('reasoning_effort_used')}; "
                        f"max_tokens_used={diagnostic.get('max_tokens_used')}; "
                        f"response_sha256={diagnostic.get('response_digest')}"
                    )
        else:
            lines.append("- Disabled; linear hypothesis generation was used.")

        lines.extend(["", "## Proof-state search"])
        if report.proof_search_summary.enabled:
            summary = report.proof_search_summary
            lines.extend(
                [
                    f"- Mode: {summary.mode.value}",
                    f"- Supported adapter: {str(summary.supported).lower()}",
                    f"- Outcome: {summary.outcome.value}",
                    f"- Proof iterations: {summary.iterations}",
                    f"- Proof graphs: {summary.node_count} nodes, {summary.edge_count} edges",
                    f"- Refutation iterations: {summary.refutation_iterations}",
                    (
                        "- Refutation graphs: "
                        f"{summary.refutation_node_count} nodes, "
                        f"{summary.refutation_edge_count} edges"
                    ),
                    f"- Sketch revisions: {summary.revisions}",
                    (
                        "- Invented lemmas: "
                        f"{summary.admitted_invented_lemma_count}/"
                        f"{summary.invented_lemma_count} admitted"
                    ),
                    f"- Proof nodes invalidated by refutation: {summary.killed_proof_node_count}",
                    f"- New verified personal-mathlib lemmas: {summary.personal_mathlib_writes}",
                    f"- Elapsed ms: {summary.elapsed_ms:.3f}",
                    f"- Reason: {summary.reason or 'None'}",
                ]
            )
            if summary.subgoals:
                lines.append("- Sketch subgoals:")
                for subgoal in summary.subgoals:
                    lines.append(
                        f"  - {subgoal.id}: outcome={subgoal.outcome}; "
                        f"required={str(subgoal.required).lower()}; "
                        f"invented={str(subgoal.invented).lower()}; "
                        f"dependencies={subgoal.dependencies}; iterations={subgoal.iterations}"
                    )
            if summary.exchange_events:
                lines.append(f"- Verified dual-search exchanges: {len(summary.exchange_events)}")
            if summary.steps:
                lines.append("- Selected verified path:")
                for step in summary.steps:
                    lines.append(
                        f"  - {step.index}. {step.action}: {step.label}; "
                        f"verified={str(step.verified).lower()}; outcome={step.outcome}"
                    )
            else:
                lines.append("- No selected path was recorded.")
        else:
            lines.append("- Disabled.")

        lines.extend(["", "## Proof by Absence Engine"])
        if report.proof_by_absence_summaries:
            for summary in report.proof_by_absence_summaries:
                lines.extend(
                    [
                        f"- Hypothesis: {summary.hypothesis_id}",
                        f"  - Status: {summary.status.value}",
                        f"  - Target obligations: {summary.target_obligations or 'None'}",
                        f"  - Invariants: {len(summary.invariants)}",
                        f"  - Mining operators: {len(summary.mining_diagnostics)}",
                        f"  - Mining operator errors: "
                        f"{sum(item.status.value == 'error' for item in summary.mining_diagnostics)}",
                        f"  - Closure backends: {len(summary.closure_backend_diagnostics)}",
                        f"  - Closure backend successes: "
                        f"{sum(item.status.value == 'closed' and item.exact for item in summary.closure_backend_diagnostics)}",
                        f"  - Devil attacks: {len(summary.attacks)}",
                        f"  - Resolved attacks: "
                        f"{sum(item.status == 'refuted' and item.verified for item in summary.attack_resolutions)}",
                        f"  - Exact closure: {str(summary.exact_closure).lower()}",
                        f"  - Completeness verified: "
                        f"{str(summary.completeness_verified).lower()}",
                        f"  - Verification level: {summary.verification_level.name} "
                        f"({int(summary.verification_level)})",
                        f"  - Confidence ceiling: {summary.confidence_ceiling:.2f}",
                        f"  - Constraint graph: {len(summary.constraint_nodes)} nodes, "
                        f"{len(summary.constraint_edges)} edges",
                        f"  - ProofDAG mirror: {summary.proof_dag_node_count} nodes, "
                        f"{summary.proof_dag_edge_count} edges",
                        f"  - LLM attack enabled: {str(summary.llm_attack_enabled).lower()}",
                        f"  - LLM attack reasoning effort: {summary.llm_attack_reasoning_effort or 'None'}",
                        f"  - LLM attack max tokens: {summary.llm_attack_max_tokens}",
                        f"  - LLM attack timeout seconds: {summary.llm_attack_timeout_seconds:.3f}",
                        f"  - LLM attack attempts: {summary.llm_attack_attempts}",
                        f"  - LLM attack provider invocations: "
                        f"{summary.llm_attack_provider_invocations}",
                        f"  - LLM attack requests: {summary.llm_attack_requests}",
                        f"  - LLM attack successful requests: "
                        f"{summary.llm_attack_successful_requests}",
                        f"  - LLM attack failed requests: "
                        f"{summary.llm_attack_failed_requests}",
                        f"  - LLM attack token-exhausted requests: "
                        f"{summary.llm_attack_token_exhausted_requests}",
                        f"  - LLM attack error: {summary.llm_attack_error or 'None'}",
                        f"  - Reason: {summary.reason or 'None'}",
                    ]
                )
                for diagnostic in summary.mining_diagnostics:
                    lines.append(
                        f"  - Miner {diagnostic.operator}: {diagnostic.status.value}; "
                        f"produced={diagnostic.produced_count}; "
                        f"elapsed_ms={diagnostic.elapsed_ms:.3f}; {diagnostic.reason}"
                    )
                for backend in summary.closure_backend_diagnostics:
                    lines.append(
                        f"  - Closure backend {backend.backend}: {backend.status.value}; "
                        f"exact={str(backend.exact).lower()}; "
                        f"level={backend.verification_level.name}; "
                        f"elapsed_ms={backend.elapsed_ms:.3f}; {backend.reason}"
                    )
                for invariant in summary.invariants:
                    lines.append(
                        f"  - Invariant {invariant.id} [{invariant.kind}]: "
                        f"verified={str(invariant.verified).lower()}; {invariant.statement}"
                    )
                for attack, resolution in zip(
                    summary.attacks, summary.attack_resolutions, strict=False
                ):
                    lines.append(
                        f"  - Attack {attack.id} [{attack.attack_vector}]: "
                        f"{resolution.status}; verified={str(resolution.verified).lower()}"
                    )
        else:
            lines.append("- Disabled or no eligible completeness obligation was reached.")

        lines.extend(["", "## Strategy memory"])
        if report.memory_matches:
            for match in report.memory_matches:
                lines.append(
                    f"- {match.record.id}: {match.record.strategy_name}; "
                    f"similarity={match.similarity:.3f}; "
                    f"level={match.record.verification_level.name}; prior-only=true"
                )
        else:
            lines.append("- No prior strategy was retrieved.")

        lines.extend(["", "## Negative knowledge"])
        if report.failure_pattern_matches:
            for match in report.failure_pattern_matches:
                lines.append(
                    f"- {match.pattern.id}: {match.pattern.failure_mode}; "
                    f"similarity={match.similarity:.3f}; "
                    f"guidance={match.pattern.avoidance_guidance}; prior-only=true"
                )
        else:
            lines.append("- No structurally similar failure pattern was retrieved.")

        lines.extend(["", "## Hypothesis competition"])
        if report.competition_rounds:
            for competition in report.competition_rounds:
                lines.append(
                    f"- Round {competition.round_index}: leader="
                    f"{competition.leader_hypothesis_id or 'None'}; "
                    "leader_is_not_truth_assignment=true"
                )
                for standing in competition.standings:
                    lines.append(
                        f"  - #{standing.rank} {standing.hypothesis_id}: "
                        f"score={standing.effective_score:.3f}, "
                        f"evidence={standing.effective_evidence:.3f}, "
                        f"level={standing.max_verification_level.name}, "
                        f"status={standing.status.value}"
                    )
        else:
            lines.append("- No competition round recorded.")

        lines.extend(["", "## Compute allocation"])
        if report.compute_budget.enabled:
            lines.extend(
                [
                    f"- Total units: {report.compute_budget.total_units}",
                    f"- Spent units: {report.compute_budget.spent_units}",
                    f"- Remaining units: {report.compute_budget.remaining_units}",
                ]
            )
            for allocation in report.budget_allocations:
                for action in allocation.actions:
                    lines.append(
                        f"- Iteration {allocation.iteration}, decision "
                        f"{allocation.decision_index}: {action.hypothesis_id} -> "
                        f"{action.request_name}; cost={action.allocated_units}; "
                        f"EVI={action.expected_value_of_information:.4f}; "
                        f"priority={action.priority_score:.4f}; "
                        f"exploration={str(action.exploration).lower()}"
                    )
        else:
            lines.append("- Disabled; legacy linear tool execution was used.")

        lines.extend(["", "## Experiments"])
        for experiment in report.experiments:
            lines.extend(
                [
                    f"- {experiment.id}: {experiment.tool_name}",
                    f"  - Status: {experiment.status.value}",
                    f"  - Verification level: {experiment.verification_level.name} "
                    f"({int(experiment.verification_level)})",
                    f"  - Output: {experiment.output_data or 'None'}",
                    f"  - Notes: {experiment.notes or 'None'}",
                ]
            )


        stop_reason = (
            report.run_metrics.stop_reason.value
            if report.run_metrics.stop_reason
            else "unknown"
        )
        lines.extend(
            [
                "",
                "## Run accounting",
                f"- Iterations completed: {report.run_metrics.iterations_completed}",
                f"- Evidence records: {report.run_metrics.evidence_records}",
                f"- Experiments run: {report.run_metrics.experiments_run}",
                f"- Tool calls: {report.run_metrics.tool_calls}",
                f"- Evidence cache hits: {report.run_metrics.evidence_cache_hits}",
                f"- Semantic candidates merged: "
                f"{report.run_metrics.semantic_candidates_merged}",
                f"- Derived evidence results: "
                f"{report.run_metrics.derived_evidence_results}",
                f"- Cross-candidate refutations: "
                f"{report.run_metrics.cross_candidate_refutations}",
                f"- Proof by absence runs: {report.run_metrics.proof_by_absence_runs}",
                f"- Proof by absence invariants: "
                f"{report.run_metrics.proof_by_absence_invariants}",
                f"- Proof by absence attacks: {report.run_metrics.proof_by_absence_attacks}",
                f"- Proof by absence closed: {report.run_metrics.proof_by_absence_closed}",
                f"- PBAE closure backend runs: "
                f"{report.run_metrics.proof_by_absence_closure_backend_runs}",
                f"- PBAE closure backend closed: "
                f"{report.run_metrics.proof_by_absence_closure_backend_closed}",
                f"- PBAE closure backend timeouts: "
                f"{report.run_metrics.proof_by_absence_closure_backend_timeouts}",
                f"- PBAE closure backend errors: "
                f"{report.run_metrics.proof_by_absence_closure_backend_errors}",
                f"- PBAE closure backend unavailable: "
                f"{report.run_metrics.proof_by_absence_closure_backend_unavailable}",
                f"- LLM calls: {report.run_metrics.llm_calls}",
                f"- LLM API requests: {report.run_metrics.llm_api_requests}",
                f"- LLM prompt tokens: {report.run_metrics.llm_prompt_tokens}",
                f"- LLM completion tokens: {report.run_metrics.llm_completion_tokens}",
                f"- LLM reasoning tokens: {report.run_metrics.llm_reasoning_tokens}",
                f"- LLM cached prompt tokens: {report.run_metrics.llm_cached_prompt_tokens}",
                f"- LLM total tokens: {report.run_metrics.llm_total_tokens}",
                f"- LLM provider: {report.run_metrics.llm_provider_name or 'None'}",
                f"- LLM model: {report.run_metrics.llm_model or 'None'}",
                f"- Swarm agents run: {report.run_metrics.swarm_agents_run}",
                f"- Memory records written: {report.run_metrics.memory_records_written}",
                f"- Negative patterns written: {report.run_metrics.negative_patterns_written}",
                f"- Compute units spent: {report.run_metrics.compute_units_spent}",
                f"- Event count: {report.run_metrics.event_count}",
                f"- Audit records written: {report.run_metrics.audit_records_written}",
                f"- Elapsed ms: {report.run_metrics.elapsed_ms:.3f}",
                f"- Stop reason: {stop_reason}",
            ]
        )
        if report.run_metrics.stage_timings_ms:
            lines.append("- Stage timings ms:")
            for stage, elapsed in sorted(report.run_metrics.stage_timings_ms.items()):
                lines.append(f"  - {stage}: {elapsed:.3f}")

        lines.extend(["", "## Counterexamples"])
        lines.extend(self._counterexample_lines(report))

        lines.extend(
            [
                "",
                "## Claim verdict",
                report.claim_verdict.value,
                "",
                "## Verification level",
                f"{report.verification_level.name} ({int(report.verification_level)})",
                "",
                "## Critic issues",
            ]
        )
        issues = [
            issue
            for critic_report in report.critic_reports
            for issue in critic_report.issues
        ]
        if issues:
            lines.extend(
                f"- [{issue.severity.value}] {issue.message} "
                f"(blocking: {str(issue.blocking).lower()})"
                for issue in issues
            )
        else:
            lines.append("- None.")

        lines.extend(
            [
                "",
                "## Final answer",
                report.final_answer,
                "",
                "## Known gaps",
            ]
        )
        if report.known_gaps:
            lines.extend(f"- {gap}" for gap in report.known_gaps)
        else:
            lines.append("- None recorded.")

        lines.extend(
            [
                "",
                "## Evidence confidence profile",
                f"- Candidate validity confidence: {report.candidate_validity_confidence:.2f}",
                f"- Answer completeness confidence: {report.answer_completeness_confidence:.2f}",
                f"- Report confidence: {report.confidence:.2f}",
                "",
            ]
        )
        if report.obligation_confidence:
            lines.append("- Obligation confidence:")
            lines.extend(
                f"  - {name}: {value:.2f}"
                for name, value in sorted(report.obligation_confidence.items())
            )
        return "\n".join(lines)

    def _counterexample_lines(self, report: FinalReport) -> list[str]:
        parsed_claims = self._parsed_claims_by_hypothesis(report)
        relevant = [
            experiment
            for experiment in report.experiments
            if experiment.counterexample is not None
            or experiment.tool_name == "counterexample_search"
        ]
        if not relevant:
            return ["- Counterexample search not run."]

        lines: list[str] = []
        for experiment in relevant:
            parsed_claim = parsed_claims.get(experiment.hypothesis_id)
            if is_any_trusted_counterexample(parsed_claim, experiment):
                prefix = (
                    "Candidate counterexample found"
                    if experiment.output_data.get("candidate_counterexample_validated") is True
                    else "Counterexample found"
                )
                lines.append(
                    f"- {prefix} for {experiment.hypothesis_id}: {experiment.counterexample}"
                )
            elif (
                experiment.counterexample is not None
                and experiment.output_data.get("counterexample_validated") is False
            ):
                lines.append(f"- Invalid candidate rejected: {experiment.counterexample}")
            elif experiment.status == ExperimentStatus.COUNTEREXAMPLE_FOUND:
                lines.append("- Counterexample result was not trusted after validation.")
            elif experiment.tool_name == "counterexample_search":
                if experiment.status == ExperimentStatus.PASSED:
                    lines.append("- Search passed: no counterexample found in the bounded range.")
                elif experiment.status == ExperimentStatus.SKIPPED:
                    lines.append(f"- Search skipped: {experiment.notes or 'No details.'}")
                elif experiment.status == ExperimentStatus.UNSUPPORTED:
                    lines.append(f"- Search unsupported: {experiment.notes or 'No details.'}")
                elif experiment.status == ExperimentStatus.ERROR:
                    lines.append(f"- Search errored: {experiment.error or experiment.notes}")
                else:
                    lines.append(f"- Search ended with status {experiment.status.value}.")
        return lines or ["- Counterexample search not run."]

    def _final_answer(self, state: TaskState, claim_verdict: ClaimVerdict) -> str:
        best = self._best_hypothesis(state)
        if self._is_synthesis_task(state) and best is None and any(
            hypothesis.status == HypothesisStatus.REFUTED
            for hypothesis in state.hypotheses
        ):
            return (
                "Every tested answer candidate was decisively refuted. The original synthesis "
                "problem remains unresolved because no viable complete answer was obtained."
            )
        if claim_verdict == ClaimVerdict.REFUTED:
            counterexample = self._first_counterexample(state)
            candidate = best.candidate_answer if best is not None else None
            prefix = f"The candidate answer {candidate!r} is refuted" if candidate else "The claim is false"
            return f"{prefix}. A validated counterexample was found: {counterexample}."

        if claim_verdict == ClaimVerdict.PROVEN:
            if best is not None and best.candidate_answer:
                return (
                    f"The verified answer candidate is: {best.candidate_answer}. "
                    "A formal machine-checkable proof is available."
                )
            return "A formal machine-checkable proof is available for the claim."

        if claim_verdict == ClaimVerdict.SUPPORTED:
            if best is not None and best.candidate_answer:
                level = self._hypothesis_level(best)
                return (
                    f"The current answer candidate is: {best.candidate_answer}. "
                    f"All declared obligations have evidence at level {level.name}; this is not "
                    "a Lean-accepted formal proof unless the level is FORMAL."
                )
            solutions = self._verified_solutions(state)
            if solutions:
                return (
                    f"The equation solutions are {solutions}. They are symbolically "
                    "supported by substitution, but no formal machine-checkable proof was produced."
                )
            return (
                "The claim is supported by symbolic and/or bounded evidence, but no formal "
                "machine-checkable proof has been produced."
            )

        if best is not None and best.candidate_answer and best.evidence_count > 0:
            missing = self._missing_obligations(best)
            suffix = (
                " Missing obligations: " + ", ".join(missing) + "."
                if missing
                else " The available evidence is still insufficient for support."
            )
            return (
                f"A concrete candidate was obtained: {best.candidate_answer}. "
                "It has partial deterministic evidence but is not yet a resolved answer."
                + suffix
            )
        return "The system did not obtain applicable evidence strong enough to resolve the claim."

    @staticmethod
    def _hypothesis_level(hypothesis) -> VerificationLevel:
        return max(
            (result.level for result in hypothesis.verifier_results),
            default=VerificationLevel.UNCHECKED,
        )

    def _best_hypothesis(self, state: TaskState):
        candidates = self._viable_hypotheses(state)
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda hypothesis: (
                obligation_coverage_key(hypothesis),
                int(self._hypothesis_level(hypothesis)),
                hypothesis.evidence_count,
                hypothesis.confidence,
                bool(hypothesis.candidate_answer),
            ),
        )

    @staticmethod
    def _is_synthesis_task(state: TaskState) -> bool:
        contract = (
            state.problem_spec.research_contract
            if state.problem_spec is not None
            else None
        )
        return bool(contract is not None and contract.requires_concrete_answer)

    def _viable_hypotheses(self, state: TaskState):
        if not self._is_synthesis_task(state):
            return list(state.hypotheses)
        return [
            hypothesis
            for hypothesis in state.hypotheses
            if hypothesis.status not in {
                HypothesisStatus.REFUTED,
                HypothesisStatus.DEPRECATED,
            }
        ]

    @staticmethod
    def _missing_obligations(hypothesis) -> list[str]:
        missing: set[str] = set()
        for result in hypothesis.verifier_results:
            values = result.details.get("missing_obligations", [])
            if isinstance(values, list):
                missing.update(str(value) for value in values)
        return sorted(missing)

    def _known_gaps(self, state: TaskState, verification_level: VerificationLevel) -> list[str]:
        excluded_ids = {
            hypothesis.id
            for hypothesis in state.hypotheses
            if self._is_synthesis_task(state)
            and hypothesis.status in {HypothesisStatus.REFUTED, HypothesisStatus.DEPRECATED}
        }
        gaps = [
            issue.message
            for critic_report in state.critic_reports
            for issue in critic_report.issues
            if issue.hypothesis_id not in excluded_ids
            and (issue.blocking or issue.severity.value in {"warning", "info"})
        ]
        if verification_level < VerificationLevel.FORMAL:
            gaps.append("No Lean-accepted machine-checkable proof was produced for this run.")
        return list(dict.fromkeys(gaps))

    def _max_verification_level(self, state: TaskState) -> VerificationLevel:
        levels = [
            verifier_result.level
            for hypothesis in self._viable_hypotheses(state)
            for verifier_result in hypothesis.verifier_results
        ]
        return max(levels, default=VerificationLevel.UNCHECKED)

    def _claim_verdict(self, state: TaskState) -> ClaimVerdict:
        hypotheses = self._viable_hypotheses(state)
        if not self._is_synthesis_task(state) and any(
            hypothesis.status == HypothesisStatus.REFUTED
            for hypothesis in state.hypotheses
        ):
            return ClaimVerdict.REFUTED
        if any(hypothesis.status == HypothesisStatus.PROVEN for hypothesis in hypotheses):
            return ClaimVerdict.PROVEN
        if any(
            verifier_result.supports_claim
            for hypothesis in hypotheses
            for verifier_result in hypothesis.verifier_results
        ):
            return ClaimVerdict.SUPPORTED
        return ClaimVerdict.UNRESOLVED

    def _confidence_for_verdict(
        self,
        verdict: ClaimVerdict,
        level: VerificationLevel,
        state: TaskState,
        *,
        candidate_validity_confidence: float,
    ) -> float:
        if verdict == ClaimVerdict.REFUTED:
            return 0.95 if self._first_counterexample(state) else 0.70
        if verdict == ClaimVerdict.UNRESOLVED:
            # An unresolved synthesis answer can still contain a machine-checked valid family or
            # witness.  Preserve that evidence without pretending the missing completeness proof
            # is closed; the separate completeness confidence remains authoritative.
            if (
                state.problem_spec is not None
                and state.problem_spec.task_kind
                in {
                    ProblemTaskKind.FIND_ALL,
                    ProblemTaskKind.OPTIMIZE_MIN,
                    ProblemTaskKind.OPTIMIZE_MAX,
                    ProblemTaskKind.FUNCTIONAL_EQUATION,
                    ProblemTaskKind.CLASSIFY,
                }
            ):
                return candidate_validity_confidence
            return 0.0
        if verdict == ClaimVerdict.PROVEN:
            return 1.0
        return {
            VerificationLevel.UNCHECKED: 0.00,
            VerificationLevel.LLM_ONLY: 0.10,
            VerificationLevel.SAMPLED_TESTS: 0.35,
            VerificationLevel.BOUNDED_EXHAUSTIVE: 0.55,
            VerificationLevel.SYMBOLIC: 0.75,
            VerificationLevel.FORMAL: 1.00,
        }[level]

    def _evidence_confidence_profile(
        self,
        state: TaskState,
    ) -> tuple[float, float, dict[str, float]]:
        if state.problem_spec is None:
            return 0.0, 0.0, {}

        synthesis_task = state.problem_spec.task_kind in {
            ProblemTaskKind.FIND_ALL,
            ProblemTaskKind.OPTIMIZE_MIN,
            ProblemTaskKind.OPTIMIZE_MAX,
            ProblemTaskKind.FUNCTIONAL_EQUATION,
            ProblemTaskKind.CLASSIFY,
        }
        if not synthesis_task:
            level = self._max_verification_level(state)
            value = self._confidence_for_level(level)
            return value, value, {}

        completeness_names = {
            "candidate_completeness",
            "candidate_necessity",
            "global_lower_bound",
            "global_upper_bound",
        }
        candidates: list[tuple[float, float, dict[str, float]]] = []
        for hypothesis in self._viable_hypotheses(state):
            if not hypothesis.candidate_answer:
                continue
            candidate_obligation_levels = obligation_levels(hypothesis)
            confidence_by_obligation = {
                name: self._confidence_for_level(level)
                for name, level in candidate_obligation_levels.items()
            }
            validity_values = [
                confidence
                for name, confidence in confidence_by_obligation.items()
                if name not in completeness_names
            ]
            completeness_values = [
                confidence
                for name, confidence in confidence_by_obligation.items()
                if name in completeness_names
            ]
            validity = min(validity_values) if validity_values else 0.0
            completeness = min(completeness_values) if completeness_values else validity
            candidates.append((validity, completeness, confidence_by_obligation))

        if not candidates:
            return 0.0, 0.0, {}
        return max(
            candidates,
            key=lambda item: (item[0], item[1], sum(item[2].values())),
        )

    @staticmethod
    def _confidence_for_level(level: VerificationLevel) -> float:
        return {
            VerificationLevel.UNCHECKED: 0.00,
            VerificationLevel.LLM_ONLY: 0.10,
            VerificationLevel.SAMPLED_TESTS: 0.35,
            VerificationLevel.BOUNDED_EXHAUSTIVE: 0.55,
            VerificationLevel.SYMBOLIC: 0.75,
            VerificationLevel.FORMAL: 1.00,
        }[level]

    def _first_counterexample(self, state: TaskState) -> dict[str, object] | None:
        parsed_claims = {
            hypothesis.id: parsed_claim_from_metadata(hypothesis.metadata)
            for hypothesis in state.hypotheses
        }
        for experiment in state.experiment_results:
            parsed_claim = parsed_claims.get(experiment.hypothesis_id)
            if (
                is_any_trusted_counterexample(parsed_claim, experiment)
            ):
                return experiment.counterexample
        return None

    def _verified_solutions(self, state: TaskState) -> list[object]:
        for experiment in state.experiment_results:
            if (
                experiment.tool_name == "algebra_solve"
                and experiment.status == ExperimentStatus.PASSED
            ):
                solutions = experiment.output_data.get("solutions", [])
                if isinstance(solutions, list):
                    return solutions
        return []

    @staticmethod
    def _render_semantic_conventions(problem_spec) -> str:
        values = problem_spec.semantic_conventions.model_dump(mode="json", exclude_none=True)
        if not values:
            return "None"
        return ", ".join(f"{key}={value}" for key, value in sorted(values.items()))

    @staticmethod
    def _render_side_conditions(problem_spec) -> str:
        contract = problem_spec.research_contract
        if contract is None or not contract.side_conditions:
            return "None"
        rendered: list[str] = []
        for condition in contract.side_conditions:
            interpretation = condition.interpretation or "/".join(condition.alternatives) or "unspecified"
            rendered.append(
                f"{condition.kind}[{condition.semantics.value}]: {interpretation}"
            )
        return "; ".join(rendered)

    def _join_or_none(self, values: list[str]) -> str:
        return ", ".join(values) if values else "None"

    def _parsed_claims_by_hypothesis(
        self,
        report: FinalReport,
    ) -> dict[str, ParsedClaim | None]:
        return {
            hypothesis.id: parsed_claim_from_metadata(hypothesis.metadata)
            for hypothesis in report.hypotheses
        }
