from __future__ import annotations

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import (
    ClaimVerdict,
    ExperimentStatus,
    HypothesisStatus,
    MathDomain,
    VerificationLevel,
)
from math_research_agent.math_tools.sympy_tool import (
    factor_known_integer_expression,
    solve_univariate_polynomial_equation,
)


def run_agent(problem: str) -> MathResearchAgent:
    agent = MathResearchAgent(config=AgentConfig(brute_force_min=-20, brute_force_max=100))
    agent.run(problem)
    return agent


def test_full_agent_loop_for_n_cubed_minus_n() -> None:
    agent = run_agent("Prove that n^3 - n is divisible by 6 for every integer n.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.problem_spec is not None
    assert state.problem_spec.target_claim == "n^3 - n is divisible by 6 for every integer n"
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC
    assert any(
        experiment.tool_name == "bounded_integer_divisibility"
        and experiment.status == ExperimentStatus.PASSED
        for experiment in state.experiment_results
    )
    assert any(
        experiment.tool_name == "counterexample_search"
        and experiment.status == ExperimentStatus.PASSED
        for experiment in state.experiment_results
    )
    assert any(
        experiment.status == ExperimentStatus.SYMBOLIC_SUPPORT
        and "All residue classes modulo 6 were checked."
        in " ".join(experiment.output_data["symbolic_argument"])
        for experiment in state.experiment_results
    )
    assert "formal machine-checkable proof is available" not in (
        state.final_report.final_answer.lower()
    )


def test_full_agent_loop_refutes_all_odd_numbers_are_prime() -> None:
    agent = run_agent("Find counterexample to all odd numbers are prime.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.problem_spec is not None
    assert state.problem_spec.target_claim == "all odd numbers are prime"
    assert state.problem_spec.requested_output == "counterexample"
    assert state.final_report.claim_verdict == ClaimVerdict.REFUTED
    assert state.hypotheses[0].status == HypothesisStatus.REFUTED
    counterexample = next(
        experiment.counterexample
        for experiment in state.experiment_results
        if experiment.counterexample is not None
    )
    assert counterexample["n"] == 9
    assert counterexample["premise"] == "odd"
    assert counterexample["conclusion"] == "prime"
    assert counterexample["premise_satisfied"] is True
    assert counterexample["conclusion_satisfied"] is False
    assert "The claim is false" in state.final_report.final_answer


def test_full_agent_loop_refutes_all_primes_are_odd_with_two() -> None:
    agent = run_agent("Find counterexample to all primes are odd.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.problem_spec is not None
    assert state.problem_spec.target_claim == "all primes are odd"
    assert state.final_report.claim_verdict == ClaimVerdict.REFUTED
    counterexample = next(
        experiment.counterexample
        for experiment in state.experiment_results
        if experiment.counterexample is not None
    )
    assert counterexample["n"] == 2
    assert counterexample["premise"] == "prime"
    assert counterexample["conclusion"] == "odd"
    assert counterexample["premise_satisfied"] is True
    assert counterexample["conclusion_satisfied"] is False
    assert counterexample["n"] != 9


def test_full_agent_loop_refutes_all_even_integers_are_composite_with_two() -> None:
    agent = run_agent("Find counterexample to all even integers are composite.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.REFUTED
    counterexample = next(
        experiment.counterexample
        for experiment in state.experiment_results
        if experiment.counterexample is not None
    )
    assert counterexample["n"] == 2
    assert counterexample["premise"] == "even"
    assert counterexample["conclusion"] == "composite"


def test_full_agent_loop_refutes_euler_prime_polynomial() -> None:
    agent = run_agent("n^2 + n + 41 is prime for all n")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.REFUTED
    counterexamples = [
        experiment.counterexample
        for experiment in state.experiment_results
        if experiment.counterexample is not None
    ]
    assert counterexamples[0] is not None
    assert counterexamples[0]["n"] == 41
    assert counterexamples[0]["value"] == 1763
    assert counterexamples[0]["value_is_prime"] is False
    assert "41" in counterexamples[0]["factorization"]
    assert "43" in counterexamples[0]["factorization"]
    assert "The claim is false" in state.final_report.final_answer


def test_full_agent_loop_solves_quadratic_without_irrelevant_divisibility_tools() -> None:
    agent = run_agent("Solve x^2 - 5x + 6 = 0.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.problem_spec is not None
    assert state.problem_spec.domain == MathDomain.ALGEBRA
    assert state.problem_spec.target_claim == "x^2 - 5x + 6 = 0"
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC
    assert [experiment.tool_name for experiment in state.experiment_results] == [
        "algebra_solve"
    ]
    algebra_result = state.experiment_results[0]
    assert algebra_result.output_data["solutions"] == [2, 3]
    assert "Counterexample search not run." in state.final_report.markdown


def test_full_agent_loop_solves_x_squared_minus_four() -> None:
    agent = run_agent("Solve x^2 - 4 = 0.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.experiment_results[0].output_data["solutions"] == [-2, 2]


def test_full_agent_loop_solves_perfect_square_quadratic() -> None:
    agent = run_agent("Solve x^2 + 2x + 1 = 0.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.experiment_results[0].output_data["solutions"] == [-1]


def test_full_agent_loop_supports_n_squared_plus_n_divisible_by_two() -> None:
    agent = run_agent("Prove that n^2 + n is divisible by 2 for every integer n.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC
    assert any(
        experiment.status == ExperimentStatus.SYMBOLIC_SUPPORT
        and "All residue classes modulo 2 were checked."
        in " ".join(experiment.output_data["symbolic_argument"])
        for experiment in state.experiment_results
    )


def test_full_agent_loop_supports_n_squared_minus_n_divisible_by_two() -> None:
    agent = run_agent("Prove that n^2 - n is divisible by 2 for every integer n.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC


def test_false_divisibility_claim_gets_counterexample() -> None:
    agent = run_agent("Prove that n^2 + n is divisible by 3 for every integer n.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.REFUTED
    counterexample = next(
        experiment.counterexample
        for experiment in state.experiment_results
        if experiment.counterexample is not None
    )
    assert counterexample["remainder_mod_3"] != 0


def test_general_symbolic_divisibility_supports_small_moduli() -> None:
    supported_claims = [
        "n^3 - n is divisible by 6 for every integer n",
        "n^2 + n is divisible by 2 for every integer n",
        "n^2 - n is divisible by 2 for every integer n",
        "n^4 - n^2 is divisible by 12 for every integer n",
    ]

    for claim in supported_claims:
        result = factor_known_integer_expression(claim, hypothesis_id="H1")
        assert result.status == ExperimentStatus.SYMBOLIC_SUPPORT
        assert result.verification_level == VerificationLevel.SYMBOLIC


def test_symbolic_divisibility_returns_unsupported_above_modulus_cap() -> None:
    result = factor_known_integer_expression(
        "n^2 + n is divisible by 501 for every integer n",
        hypothesis_id="H1",
        max_symbolic_modulus=500,
    )

    assert result.status == ExperimentStatus.UNSUPPORTED
    assert result.verification_level == VerificationLevel.UNCHECKED


def test_algebra_solver_returns_unsupported_for_rational_equation() -> None:
    result = solve_univariate_polynomial_equation("1/(x-1) = 0", hypothesis_id="H1")

    assert result.status == ExperimentStatus.UNSUPPORTED


def test_full_agent_loop_supports_basic_inequality_symbolically() -> None:
    agent = run_agent("Prove that a^2 + b^2 >= 2ab.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.problem_spec is not None
    assert state.problem_spec.target_claim == "a^2 + b^2 >= 2ab"
    assert state.problem_spec.domain == MathDomain.INEQUALITY
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC
    assert [experiment.tool_name for experiment in state.experiment_results] == [
        "inequality_rewrite"
    ]
    assert any(
        experiment.tool_name == "inequality_rewrite"
        and experiment.status == ExperimentStatus.SYMBOLIC_SUPPORT
        and experiment.output_data["factorization"] == "(a - b)**2"
        for experiment in state.experiment_results
    )
    assert "formal machine-checkable proof is available" not in (
        state.final_report.final_answer.lower()
    )


def test_full_agent_loop_handles_divisibility_by_zero_without_crashing() -> None:
    agent = run_agent("Prove that n^2 + n is divisible by 0 for every integer n.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.UNRESOLVED
    assert any(
        experiment.status == ExperimentStatus.ERROR
        and experiment.error == "Divisibility by zero is undefined."
        for experiment in state.experiment_results
    )


def test_multiletter_variable_divisibility_is_supported() -> None:
    agent = run_agent(
        "Prove that number^2 + number is divisible by 2 for every integer number."
    )
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC


def test_proof_style_equation_is_not_treated_as_solve_request() -> None:
    agent = run_agent("Prove that x^2 + 1 = 0.")
    state = agent.last_state

    assert state is not None
    assert state.problem_spec is not None
    assert state.final_report is not None
    assert state.problem_spec.requested_output == "proof"
    assert state.experiment_results[0].status == ExperimentStatus.SKIPPED
    assert state.final_report.claim_verdict == ClaimVerdict.UNRESOLVED


def test_additional_inequality_sum_of_squares_supported() -> None:
    agent = run_agent("Prove that x^2 + y^2 >= 0.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC


def test_inequality_square_difference_supported() -> None:
    agent = run_agent("Prove that x^2 + y^2 >= 2*x*y.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.SUPPORTED
    assert state.final_report.verification_level == VerificationLevel.SYMBOLIC


def test_negative_square_inequality_not_supported() -> None:
    agent = run_agent("Prove that -x^2 >= 0.")
    state = agent.last_state

    assert state is not None
    assert state.final_report is not None
    assert state.final_report.claim_verdict == ClaimVerdict.UNRESOLVED


def test_report_distinguishes_no_counterexample_from_not_run() -> None:
    supported_agent = run_agent("Prove that n^3 - n is divisible by 6 for every integer n.")
    algebra_agent = run_agent("Solve x^2 - 5x + 6 = 0.")

    assert supported_agent.last_state is not None
    assert supported_agent.last_state.final_report is not None
    assert algebra_agent.last_state is not None
    assert algebra_agent.last_state.final_report is not None
    assert (
        "Search passed: no counterexample found in the bounded range."
        in supported_agent.last_state.final_report.markdown
    )
    assert "Counterexample search not run." in algebra_agent.last_state.final_report.markdown
    assert (
        "None found in the configured bounded searches"
        not in algebra_agent.last_state.final_report.markdown
    )


def test_verbose_llm_tool_names_fall_back_to_registered_divisibility_suite() -> None:
    from math_research_agent.core.schemas import Hypothesis, MathDomain
    from math_research_agent.core.task_state import TaskState
    from math_research_agent.research.claim_parser import ClaimParser
    from math_research_agent.research.experiment_runner import ExperimentRunner

    parsed = ClaimParser().parse(
        "For all integers n, n^3 - n is divisible by 6."
    )
    hypothesis = Hypothesis(
        id="H1",
        claim="For all integers n, n^3 - n is divisible by 6.",
        domain=MathDomain.NUMBER_THEORY,
        tests_to_run=[
            "Randomly test 20 integers in [-1000, 1000] and verify divisibility by 6."
        ],
        metadata={"parsed_claim": parsed.model_dump(mode="json")},
    )
    state = TaskState(original_problem=hypothesis.claim)
    state.add_hypothesis(hypothesis)
    results = ExperimentRunner(AgentConfig()).run(state, [hypothesis])
    assert {result.tool_name for result in results} == {
        "counterexample_search",
        "bounded_integer_divisibility",
        "sympy_factor",
    }
    assert all(result.status.value != "skipped" for result in results)
