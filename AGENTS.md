# AGENTS.md — Math Research Agent

This file defines how Codex should work inside this repository.

The project is a Python-based mathematical research agent. It is not a general AGI project and must not be designed as a vague autonomous “thinking machine”. The system should be a narrow, inspectable math lab where LLMs propose ideas and external tools verify, refute, score, and report them.

## Mission

Build a production-ready mathematical research assistant that can:

1. Parse a mathematical problem into structured objects.
2. Identify the domain, assumptions, constraints, and target claim.
3. Generate multiple competing hypotheses or solution strategies.
4. Test hypotheses with deterministic tools where possible.
5. Search for counterexamples.
6. Track evidence, contradictions, and proof progress.
7. Promote, weaken, refute, or deprecate hypotheses based on evidence.
8. Produce a final report with verification level, gaps, and next steps.

The core principle:

> LLMs may propose. Tools must verify. Reports must separate proven facts from guesses.

## Non-negotiable principles

- Do not treat LLM confidence as truth.
- Do not mark a result as proven unless it is actually verified by a formal or rigorous checker.
- Do not hide failed attempts. Failed hypotheses are useful negative knowledge.
- Do not create a black-box autonomous loop without state, logs, limits, and tests.
- Do not add heavy frameworks before the MVP works.
- Prefer simple, explicit Python modules over clever abstractions.
- Every major decision made by the agent must be represented in structured state.
- Every tool call must be logged with inputs, outputs, status, and errors.
- Every loop must have iteration limits, timeouts, and safe failure behavior.
- The first version should be useful on elementary algebra, number theory, inequalities, sequences, and simple combinatorics.

## Preferred stack

Use Python as the main language.

Recommended baseline:

- Python 3.11+
- Pydantic v2 for schemas
- pytest for tests
- ruff for linting
- mypy or pyright later, once the module layout stabilizes
- SymPy for the first symbolic math backend
- Standard library logging
- Optional: FastAPI later, only after CLI works

Avoid in MVP:

- LangChain / LangGraph unless explicitly requested later
- fine-tuning
- training loops
- web UI
- Lean integration
- SageMath integration
- distributed workers
- complex plugin systems

Those may come later, but the MVP must be understandable and testable first.

## Target repository layout

Use this structure unless the existing repository already defines a better one:

```text
math_research_agent/
  app/
    cli.py

  core/
    config.py
    schemas.py
    task_state.py
    agent_loop.py
    logging.py

  llm/
    provider.py
    ollama_provider.py
    mock_provider.py
    prompts/
      problem_analyzer.md
      strategy_generator.md
      hypothesis_generator.md
      proof_synthesizer.md
      critic.md
      report_writer.md

  math_tools/
    sympy_tool.py
    brute_force_tool.py
    numeric_tool.py
    counterexample_tool.py
    verifier.py

  research/
    problem_analyzer.py
    domain_classifier.py
    strategy_selector.py
    hypothesis_engine.py
    epistemic_arena.py
    experiment_runner.py
    proof_synthesizer.py
    critic.py

  memory/
    result_store.py
    pattern_store.py

  reports/
    markdown_report.py
    latex_export.py

  evals/
    benchmark_runner.py
    scoring.py
    sample_problems.jsonl

  tests/
    test_schemas.py
    test_epistemic_arena.py
    test_counterexample_tool.py
    test_agent_loop.py
```

## Architecture

The system should be built around these layers.

### 1. Problem Analyzer

Input: raw problem text.

Output: structured `ProblemSpec`.

It should identify:

- mathematical domain
- objects
- assumptions
- constraints
- target claim
- requested output type
- recommended tools
- ambiguity or missing information

The analyzer may use an LLM, but its output must follow a strict schema.

### 2. Strategy Selector

Generates possible approaches, such as:

- direct algebraic manipulation
- substitution
- induction
- modular arithmetic
- bounding
- symmetry
- invariant search
- brute force exploration
- counterexample search
- reduction to known theorem

Strategies are not final answers. They are candidates to test.

### 3. Hypothesis Engine

Generates structured hypotheses.

A hypothesis should not be plain text only. It must include:

- id
- claim
- domain
- assumptions
- expected consequences
- proposed proof route
- tests to run
- status
- score history
- evidence
- counterexamples
- verifier results
- source agent or module

### 4. Epistemic Arena

The project should include hypothesis competition, but adapt it for math.

The arena should compare hypotheses through evidence, not vibes.

Useful ideas to preserve:

- rolling score over recent results
- evidence decay
- adaptive margin
- minimum cycles before deprecation
- controlled disagreement
- anomaly/counterexample priority
- coordinator routes information but does not decide truth

Important correction:

Do not copy random-prediction swarm behavior into the math agent. In this project, “prediction” must mean a mathematically testable consequence of a hypothesis.

Example:

- Hypothesis: `n^3 - n is divisible by 6 for all integers n`.
- Prediction: for sampled integers n in range [-1000, 1000], remainder modulo 6 is 0.
- Observation: computed remainders are all 0.
- Result: supports hypothesis, but does not prove it.
- Proof status remains below formal proof until a symbolic or deductive proof is found.

### 5. Experiment Runner

Runs tests against hypotheses.

Initial tools:

- SymPy simplification, expansion, factorization, solving
- bounded brute force checks
- numeric testing for continuous expressions
- counterexample search for finite domains and sampled domains

All experiments must return structured `ExperimentResult` objects.

### 6. Verifier

The verifier must assign a verification level.

Use these levels:

```text
0 = unchecked
1 = LLM-only reasoning
2 = numeric or sampled support
3 = bounded exhaustive check
4 = symbolic verification
5 = formal proof / machine-checkable proof
```

Never present level 1-4 as a complete proof unless the problem only requires that type of check.

### 7. Critic

The critic must actively try to break the solution.

It should check:

- hidden assumptions
- invalid division by zero
- boundary cases
- quantifier mistakes
- overgeneralization from samples
- missing existence or uniqueness proof
- use of unproven lemmas
- mismatch between problem statement and solved claim

The critic should output structured objections and required fixes.

### 8. Report Writer

Reports must clearly separate:

- parsed problem
- hypotheses considered
- experiments run
- counterexamples found
- proof attempt
- verification level
- known gaps
- final answer
- confidence estimate

Confidence must be based on verifier results, not LLM self-belief.

## Hypothesis competition design

Implement `research/epistemic_arena.py` as a clean, math-specific version.

Recommended schema:

```python
class HypothesisStatus(str, Enum):
    PROPOSED = "proposed"
    TESTING = "testing"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    DEPRECATED = "deprecated"
    PROVEN = "proven"
```

Recommended scoring inputs:

- test pass rate
- symbolic support
- counterexample search result
- proof progress
- contradiction severity
- assumption complexity
- generality of the claim
- age/evidence decay

Do not use a single naive `prediction == observation` metric for math. Use typed result classes.

Suggested scoring behavior:

```text
effective_score = rolling_average(score_history, k=10)
effective_evidence = evidence_count * decay_factor^age
adaptive_margin = base_margin / sqrt(max(1, effective_evidence))
```

Deprecation rule:

A weaker hypothesis may be deprecated only if:

1. it has enough evidence history,
2. another hypothesis is stronger by more than the adaptive margin,
3. it is not the only remaining viable alternative,
4. no unresolved critic objection blocks the stronger hypothesis.

Refutation rule:

A hypothesis is refuted immediately if a valid counterexample is found.

Proving rule:

A hypothesis can become `PROVEN` only through a verifier result that justifies the claim type.

## What to take from the previous swarm idea

Take:

- typed knowledge packets
- hypothesis scoring
- rolling score
- evidence decay
- adaptive margin
- anomaly priority
- backpressure
- controlled disagreement
- coordinator that routes information but does not act as a central brain

Do not take directly:

- random prediction strings
- equality of strings as accuracy
- simulated success probability
- generic “world model” language
- many agents before one reliable loop exists
- swarm parallelism before math tools and tests exist

For this project, an “anomaly” should usually mean:

- counterexample found
- symbolic contradiction
- verifier failure
- critic found invalid proof step
- tool result conflicts with a hypothesis prediction

## MVP scope

The first milestone should implement:

1. `ProblemSpec`, `Hypothesis`, `ExperimentResult`, `VerifierResult`, `TaskState`.
2. A CLI that accepts one problem string.
3. A mock LLM provider for tests.
4. Optional Ollama provider behind an interface.
5. Problem analyzer prompt.
6. Hypothesis generator prompt.
7. SymPy tool.
8. Counterexample search tool.
9. Epistemic arena.
10. Critic.
11. Markdown report.
12. Tests for the whole loop using simple known problems.

Example MVP problems:

- Prove that `n^3 - n` is divisible by 6 for every integer n.
- Find counterexample to “all odd numbers are prime”.
- Solve `x^2 - 5x + 6 = 0`.
- Test whether `a^2 + b^2 >= 2ab` for real a, b.
- Explore the first terms of a recurrence and guess a formula.

## Coding standards

- Use type hints everywhere.
- Prefer dataclasses or Pydantic models for structured state.
- Keep functions small.
- Avoid global mutable state.
- Avoid broad `except Exception` unless re-raising or logging structured error details.
- Never silently swallow tool failures.
- Do not use `eval` on user input.
- Use timeouts for subprocesses and expensive computations.
- Do not hardcode API keys.
- Read API keys and model config from environment variables or config files.
- Make code deterministic in tests.
- Seed randomness where randomness is needed.
- Add tests for every non-trivial scoring or verifier rule.
- Keep dependencies minimal.

## LLM provider rules

LLM access must go through an interface.

Required methods should be explicit, for example:

```python
class LLMProvider(Protocol):
    async def complete_json(self, prompt: str, schema: type[T]) -> T: ...
    async def complete_text(self, prompt: str) -> str: ...
```

For Ollama:

- keep model name configurable
- support JSON/structured output where possible
- validate output with Pydantic
- retry only a small number of times
- log invalid model outputs for debugging

Never let raw LLM text directly mutate core state without schema validation.

## Testing requirements

Before considering a task done, run the relevant tests.

Preferred commands once project files exist:

```bash
python -m pytest
python -m ruff check .
```

If a command cannot run because the project is incomplete, say so in the final response and add the missing setup step.

Minimum tests:

- schema validation
- hypothesis scoring
- deprecation/refutation behavior
- counterexample search
- verifier levels
- end-to-end loop with mock LLM
- report generation

## Evaluation mindset

This project should be evaluated by behavior, not impressive logs.

Track:

- solved problems
- false proofs prevented
- counterexamples found
- unsupported claims avoided
- average verification level
- failures by domain
- regression against old benchmark tasks

A “boring but correct” agent is better than an exciting hallucinating agent.

## Anti-patterns

Do not implement:

- self-training in MVP
- fake learning metrics
- unbounded autonomous research loops
- hidden chain-of-thought storage
- huge prompt-only architecture
- agent roleplay without tool verification
- “confidence 0.95” without evidence
- final answers that hide uncertainty
- code that only works on one demo problem

## Definition of done

A feature is done only when:

1. It has typed inputs and outputs.
2. It is covered by tests.
3. It logs useful debugging information.
4. It handles failure gracefully.
5. It does not depend on unvalidated LLM text.
6. It improves the mathematical reliability of the system.
7. It can be explained in the final report.

## Current development priority

Start with the smallest reliable loop:

```text
problem text
→ ProblemSpec
→ candidate hypotheses
→ tests / counterexample search
→ epistemic scoring
→ critic
→ final Markdown report
```

Do not build the swarm first. Build one reliable researcher first. Then add competing hypothesis workers.
