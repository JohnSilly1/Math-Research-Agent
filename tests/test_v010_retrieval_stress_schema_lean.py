from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from math_research_agent.core.schemas import LeanCheckResult, LeanTranslation, VerificationLevel
from math_research_agent.formal.tactic_search import (
    LeanCLITacticDriver,
    LeanProofSearchEnvironment,
    LeanTacticObservation,
    StaticLeanTacticGenerator,
    _validate_tactic_fragment,
)
from math_research_agent.learning.lean_critic import (
    LeanAttemptExample,
    LeanCriticGate,
    LeanCriticMLP,
)
from math_research_agent.proof_search.divisibility import DivisibilityProofEnvironment
from math_research_agent.proof_search.engine import ProofMCTS
from math_research_agent.proof_search.hierarchical import DefaultSubgoalEnvironmentResolver
from math_research_agent.proof_search.models import SearchLimits, SearchOutcome
from math_research_agent.proof_search.personal_mathlib import PersonalMathlib
from math_research_agent.proof_search.refutation import DivisibilityRefutationEnvironment
from math_research_agent.proof_search.retrieval import LemmaActionEnvironment, LemmaRetriever
from math_research_agent.proof_search.schemas import (
    ProofSchemaMiner,
    ProofSchemaRetriever,
    SchemaGuidedEnvironment,
)
from math_research_agent.proof_search.service import ProofSearchService
from math_research_agent.proof_search.stress import LemmaStressTester, StressStatus
from math_research_agent.research.claim_parser import ClaimKind, ClaimParser


def residue_certificate(expression: str, variable: str, modulus: int) -> dict[str, object]:
    import sympy as sp

    expr = sp.sympify(expression, locals={variable: sp.Symbol(variable)})
    symbol = sp.Symbol(variable)
    return {
        "method": "complete_residue_exhaustion",
        "expression": sp.sstr(expr),
        "variable": variable,
        "modulus": modulus,
        "residue_evidence": [
            {
                "residue": residue,
                "value": int(expr.subs(symbol, residue)),
                "remainder": int(expr.subs(symbol, residue)) % modulus,
            }
            for residue in range(modulus)
        ],
    }


def test_personal_lemma_becomes_first_class_action_with_variable_unification(tmp_path: Path) -> None:
    library = PersonalMathlib(tmp_path / "personal.sqlite")
    try:
        lemma = library.add_symbolic_lemma(
            statement="n^3 - n is divisible by 6 for every integer n",
            certificate=residue_certificate("n**3 - n", "n", 6),
            source_problem="seed",
        )
        parsed = ClaimParser().parse("k^3 - k is divisible by 6 for every integer k")
        base = DivisibilityProofEnvironment(parsed, max_modulus=16)
        environment = LemmaActionEnvironment(base, LemmaRetriever(library, top_k=2))

        state = environment.initial_state()
        actions = environment.legal_actions(state)
        assert actions[0].key.startswith("invoke_lemma:")
        assert actions[0].metadata["lemma_key"] == lemma.key
        assert actions[0].metadata["binding"] == {"n": "k"}

        transition = environment.transition(state, actions[0])
        assert transition.outcome == SearchOutcome.PROVED
        assert transition.verified is True
        assert transition.certificate["retrieved_lemma"]["lemma_key"] == lemma.key
        assert transition.certificate["variable"] == "k"
        assert library.lemma_usage_stats(lemma.key).successes == 1
    finally:
        library.close()


def test_service_reuses_personal_lemma_instead_of_rebuilding_proof(tmp_path: Path) -> None:
    library = PersonalMathlib(tmp_path / "service.sqlite")
    try:
        claim = "n^3 - n is divisible by 6 for every integer n"
        library.add_symbolic_lemma(
            statement=claim,
            certificate=residue_certificate("n**3 - n", "n", 6),
            source_problem="seed",
        )
        summary, experiment = ProofSearchService(
            SearchLimits(max_iterations=8, timeout_seconds=2.0),
            max_modulus=16,
            personal_mathlib=library,
        ).run(claim, hypothesis_id="H1")

        assert summary.outcome.value == "symbolic_proof"
        assert summary.steps[0].action.startswith("invoke_lemma:")
        assert experiment is not None
        assert experiment.output_data["retrieved_lemma"]["statement"] == claim
    finally:
        library.close()


def test_adversarial_stress_test_refutes_and_weakens_overstrong_lemma(tmp_path: Path) -> None:
    library = PersonalMathlib(tmp_path / "stress.sqlite")
    plain = DefaultSubgoalEnvironmentResolver(max_modulus=32)

    def refutation(statement: str):
        parsed = ClaimParser().parse(statement)
        if parsed.kind != ClaimKind.DIVISIBILITY:
            return None
        return DivisibilityRefutationEnvironment(parsed, max_modulus=32)

    try:
        tester = LemmaStressTester(
            proof_resolver=plain,
            refutation_resolver=refutation,
            library=library,
            refutation_limits=SearchLimits(max_iterations=16, timeout_seconds=2.0),
            proof_limits=SearchLimits(max_iterations=16, timeout_seconds=2.0),
        )
        report = tester.stress("n^3 - n is divisible by 12 for every integer n")

        assert report.status == StressStatus.WEAKENED
        assert report.passed is False
        assert report.counterexample is not None
        assert any("divisible by 6" in item.statement for item in report.weakened_candidates)
        assert library.known_lemma_rejection(report.statement) is not None
    finally:
        library.close()


def test_schema_mining_abstracts_numbers_and_guides_puct_priors(tmp_path: Path) -> None:
    library = PersonalMathlib(tmp_path / "schemas.sqlite")
    try:
        problems = [
            "n^3 - n is divisible by 6 for every integer n",
            "n^5 - n is divisible by 30 for every integer n",
            "n^7 - n is divisible by 42 for every integer n",
        ]
        for index, problem in enumerate(problems):
            library.record_trace_payload(
                trace_id=f"trace-{index}",
                problem=problem,
                outcome="proved",
                actions=[
                    "factor_expression",
                    f"scan_residue:{2 + index}",
                    "residue_exhaustion",
                ],
            )
        schemas = ProofSchemaMiner(library).mine(
            min_occurrences=3,
            min_distinct_problems=3,
            min_steps=2,
            max_steps=5,
        )
        assert len(schemas) == 1
        schema = schemas[0]
        assert [item.kind for item in schema.pattern] == [
            "factor_expression",
            "scan_residue",
            "residue_exhaustion",
        ]
        assert schema.parameters[0].observed_values == ("2", "3", "4")

        relevant = ProofSchemaRetriever(library, top_k=2).retrieve(problems[0])
        assert relevant and relevant[0][0].key == schema.key

        parsed = ClaimParser().parse(problems[0])
        base = DivisibilityProofEnvironment(parsed, max_modulus=64)
        guided = SchemaGuidedEnvironment(base, relevant)
        original = {item.key: item.prior for item in base.legal_actions(base.initial_state())}
        adjusted = {item.key: item.prior for item in guided.legal_actions(guided.initial_state())}
        assert adjusted["factor_expression"] > original["factor_expression"]
        assert adjusted["residue_exhaustion"] > original["residue_exhaustion"]
    finally:
        library.close()


class SequenceLeanDriver:
    def inspect(
        self,
        translation: LeanTranslation,
        tactics: tuple[str, ...] | list[str],
        *,
        timeout_seconds: float,
    ) -> LeanTacticObservation:
        del translation, timeout_seconds
        tactics = tuple(tactics)
        result = LeanCheckResult(
            accepted=tactics == ("intro n", "omega"),
            return_code=0 if tactics in {("intro n",), ("intro n", "omega")} else 1,
            checker_name="fake-lean",
            source_sha256="0" * 64,
        )
        if tactics == ("intro n", "omega"):
            return LeanTacticObservation(
                valid=True,
                solved=True,
                goals=(),
                exact_check=result,
                prefix_check=None,
                exact_source="theorem fake := by intro n; omega",
                diagnostic_source=None,
                reason="solved",
            )
        if tactics == ("intro n",):
            return LeanTacticObservation(
                valid=True,
                solved=False,
                goals=("⊢ n = n",),
                exact_check=result,
                prefix_check=result,
                exact_source="",
                diagnostic_source="",
                reason="one goal",
            )
        return LeanTacticObservation(
            valid=False,
            solved=False,
            goals=(),
            exact_check=result,
            prefix_check=result,
            exact_source="",
            diagnostic_source="",
            reason="rejected",
        )


def test_real_lean_boundary_searches_verified_tactic_prefixes() -> None:
    translation = LeanTranslation(
        theorem_name="fake",
        theorem_statement="theorem fake : ∀ n : Nat, n = n",
        imports=["Mathlib"],
        translator="test",
        source_claim="forall n, n=n",
    )
    environment = LeanProofSearchEnvironment(
        translation,
        driver=SequenceLeanDriver(),
        generator=StaticLeanTacticGenerator(["intro n", "omega"]),
        per_tactic_timeout_seconds=1.0,
    )
    result = ProofMCTS(
        environment,
        SearchLimits(max_iterations=8, timeout_seconds=2.0, max_depth=4),
    ).search()

    assert result.outcome == SearchOutcome.PROVED
    assert [edge.action.metadata["tactic"] for edge in result.best_path] == ["intro n", "omega"]
    assert result.best_path[-1].certificate["method"] == "lean_kernel_tactic_sequence"
    assert result.best_path[-1].certificate["placeholder_free"] is True


class RecordingChecker:
    name = "recording"

    def check(self, source: str, *, timeout_seconds: float) -> LeanCheckResult:
        del timeout_seconds
        accepted = "exact trivial" in source or "all_goals sorry" in source
        diagnostics = "info: ⊢ True" if "trace_state" in source else "error: unsolved goals"
        return LeanCheckResult(
            accepted=accepted,
            return_code=0 if accepted else 1,
            stdout=diagnostics,
            stderr="",
            checker_name=self.name,
            source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
        )


def test_cli_lean_driver_distinguishes_diagnostic_prefix_from_exact_proof() -> None:
    translation = LeanTranslation(
        theorem_name="truth",
        theorem_statement="theorem truth : True",
        imports=["Mathlib"],
        translator="test",
        source_claim="true",
    )
    driver = LeanCLITacticDriver(RecordingChecker())

    prefix = driver.inspect(translation, ["simp"], timeout_seconds=1.0)
    assert prefix.valid is True
    assert prefix.solved is False
    assert prefix.prefix_check is not None and prefix.prefix_check.accepted

    solved = driver.inspect(translation, ["exact trivial"], timeout_seconds=1.0)
    assert solved.solved is True
    assert solved.prefix_check is None


def test_lean_tactic_boundary_rejects_proof_bypass_tokens() -> None:
    for tactic in ("sorry", "admit", "exact by sorry", "import Mathlib", "#check Nat"):
        with pytest.raises(ValueError):
            _validate_tactic_fragment(tactic)


def test_lean_critic_learns_rejection_pattern_and_only_adjusts_search_cost() -> None:
    examples = [
        LeanAttemptExample(state="⊢ x = x", tactic="rfl", accepted=True)
        for _ in range(20)
    ] + [
        LeanAttemptExample(
            state="⊢ x = x",
            tactic="exact unknown_identifier",
            accepted=False,
            stderr="unknown identifier 'unknown_identifier'",
        )
        for _ in range(20)
    ]
    model = LeanCriticMLP(dimensions=64, hidden_units=8, seed=0)
    metrics = model.train(examples, epochs=40, learning_rate=0.05, seed=0)

    success_risk = model.predict_error("⊢ x = x", "rfl")
    failure_risk = model.predict_error("⊢ x = x", "exact unknown_identifier")
    assert metrics.accuracy >= 0.90
    assert failure_risk > success_risk

    gate = LeanCriticGate(
        model,
        defer_threshold=0.70,
        minimum_training_examples=1,
        prior_floor=0.01,
    )
    assert gate.adjusted_prior("⊢ x = x", "exact unknown_identifier", 1.0) < gate.adjusted_prior(
        "⊢ x = x", "rfl", 1.0
    )

from math_research_agent.audit.hash_chain import HashChainAuditLogger
from math_research_agent.formal.tactic_search import LeanTacticSearchFormalProver
from math_research_agent.formal.tool import FormalProofTool, validate_formal_candidate
from math_research_agent.core.schemas import FormalProofCandidate, ExperimentStatus


def test_lean_tactic_search_formal_prover_reenters_normal_formal_gate() -> None:
    checker = RecordingChecker()
    prover = LeanTacticSearchFormalProver(
        checker,
        limits=SearchLimits(max_iterations=4, timeout_seconds=2.0, max_depth=2),
        tactic_generator=StaticLeanTacticGenerator(["exact trivial"]),
        per_tactic_timeout_seconds=1.0,
    )
    claim = ClaimParser().parse("n - n is divisible by 1 for every integer n")
    result = FormalProofTool(prover, checker).run(
        claim,
        hypothesis_id="H1",
        timeout_seconds=2.0,
    )

    assert result.status == ExperimentStatus.FORMAL_ACCEPTED
    assert result.verification_level == VerificationLevel.FORMAL
    assert result.formal_attempt is not None
    assert result.formal_attempt.candidate.metadata["selected_tactics"] == ["exact trivial"]


def test_formal_gate_rejects_sorry_even_when_lean_would_return_zero(tmp_path: Path) -> None:
    candidate = FormalProofCandidate(
        proof_term="by sorry",
        provider_name="malicious-or-lazy",
    )
    with pytest.raises(ValueError, match="placeholders"):
        validate_formal_candidate(candidate)

    library = PersonalMathlib(tmp_path / "placeholder.sqlite")
    try:
        source = "theorem fake : True := by sorry"
        accepted = LeanCheckResult(
            accepted=True,
            return_code=0,
            checker_name="lean",
            source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
        )
        with pytest.raises(ValueError, match="placeholders"):
            library.add_formal_lemma(
                statement="True",
                lean_name="fake",
                lean_source=source,
                checker_result=accepted,
                source_problem="test",
            )
    finally:
        library.close()


def test_lean_tactic_attempts_are_written_as_critic_training_events() -> None:
    audit = HashChainAuditLogger()
    translation = LeanTranslation(
        theorem_name="fake",
        theorem_statement="theorem fake : ∀ n : Nat, n = n",
        imports=["Mathlib"],
        translator="test",
        source_claim="forall n, n=n",
    )
    environment = LeanProofSearchEnvironment(
        translation,
        driver=SequenceLeanDriver(),
        generator=StaticLeanTacticGenerator(["intro n", "omega"]),
        per_tactic_timeout_seconds=1.0,
        audit_logger=audit,
    )
    result = ProofMCTS(
        environment,
        SearchLimits(max_iterations=8, timeout_seconds=2.0, max_depth=4),
    ).search()

    assert result.outcome == SearchOutcome.PROVED
    assert audit.records
    assert all(record.event_type == "lean_tactic_attempt" for record in audit.records)
    assert any(record.payload["solved"] is True for record in audit.records)
    assert audit.verify().valid is True
