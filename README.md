# Math Research Agent

Math Research Agent is an inspectable Python research platform for mathematical search and verification.
LLMs may propose hypotheses, but deterministic tools and verifiers determine what can be
reported as tested, supported, refuted, or proven.

## v0.12.2 closure trust-boundary hardening

v0.12.2 does not broaden the mathematical scope of the industrial closure layer. It hardens the trust boundary discovered by differential testing against v0.12.1. In particular, a conservative necessary-condition IR is now explicitly different from a fully covered source IR: the former may be used only for absence/UNSAT reasoning, while candidate synthesis and sufficiency verification require full source coverage. Numeric sign qualifiers are preserved as constraints, solver certificates are bound to authoritative problem semantics, obligation evidence is admitted through one fail-closed trust function, and local exact witnesses are separated from aggregate experiment scope.

The deterministic root-cause probe reproduces the v0.12.1 failure on `Find all positive integers n such that n^2=1 and n^3=n.` (`{-1,1}`, false exact closure) and verifies the hardened behavior in v0.12.2 (`{1}`, no false closure with SMT disabled), with zero API requests in both runs. See `HOTFIX_V0.12.2_RU.md`, `MRA_v0.12.2_CLOSURE_TRUST_HARDENING_EVIDENCE_RU.md`, and `evidence/v0.12.2/`.

The original IMO completeness bottleneck is still open by design: floor sums, permutation optimization, and higher-order functional-equation completeness remain outside this finite polynomial closure capability.

## v0.12.1 industrial closure hardening and scope correction

v0.12.1 corrects the scope claim around industrial closure: it does **not** close the original
three IMO completeness bottlenecks. Floor/sum classification, permutation optimization, and
quantification over arbitrary function families remain outside the current finite algebraic IR.
The industrial layer is a separate exact capability for conservative one-variable polynomial
classification systems, not a substitute for the remaining PBAE reasoning work.

The release also makes that capability observable in the normal production pipeline. A conjunction
such as `n^2=1 and n^3=n` is discovered by the deterministic candidate path, checked for candidate
sufficiency, and then closed by the real Gröbner complement backend without disabling the older
invariant miner. Gröbner promotion is independently cross-checked by exact univariate
gcd/square-free divisibility and is bound to the immutable source, full typed candidate, and exact
solver IR. Stale verified invariants cannot be imported across problems.

Evaluation governance is stricter as well: the packaged development-problem registry is always
included in held-out overlap checks, authoritative source-index agreement is required before an
external slice becomes trust-ready, benchmark runs are non-training by default, and the learning
trace loader quarantines development/held-out transitions unless an explicit override is supplied.
No miniF2F/PutnamBench generalization claim is made by this release because no authoritative
external corpus was available in the build environment. See [`HOTFIX_V0.12.1_RU.md`](HOTFIX_V0.12.1_RU.md)
and [`MRA_v0.12.1_INDUSTRIAL_CLOSURE_HARDENING_EVIDENCE_RU.md`](MRA_v0.12.1_INDUSTRIAL_CLOSURE_HARDENING_EVIDENCE_RU.md).

## v0.12.0 industrial completeness closure

PBAE now delegates exact finite algebraic complement closure to mature solver backends instead of
growing a custom generic rule engine. A conservative source-derived polynomial IR feeds a
killable SymPy Gröbner worker; a Rabinowitsch unit-ideal certificate can prove that no solution
exists outside a finite typed candidate. An optional Z3 SMT backend handles integer/real order and
modular constraints, and only `unsat` is proof-producing. SAT/unknown/timeout/unsupported outcomes
remain diagnostics. Gröbner and SMT share one deadline bounded by the remaining PBAE stage budget.

The solver boundary is fail-closed: quantified variables and numeric domains must be explicitly
bound in immutable problem text, untrusted expressions are parsed by a bounded arithmetic AST,
and the isolated Gröbner worker receives exact rational coefficient vectors rather than expression
strings. A held-out completeness-slice validator was also added for authoritative miniF2F or
PutnamBench cases, with provenance hashes, non-training metadata, and exact/near-overlap checks
against development canaries. No external-generalization claim is made until such a real upstream
slice is supplied and passes the gate. See [`HOTFIX_V0.12.0_RU.md`](HOTFIX_V0.12.0_RU.md) and
[`MRA_v0.12.0_INDUSTRIAL_CLOSURE_EVIDENCE_RU.md`](MRA_v0.12.0_INDUSTRIAL_CLOSURE_EVIDENCE_RU.md).

## v0.11.9 global candidate lifecycle

Competing synthesis answers now share exact existential evidence. A validated solution produced by
one `TypedCandidate` can refute a narrower competing answer only after conservative membership and
non-membership checks; the resulting counterexample is zero-cost derived evidence with complete
provenance. Refuted candidates leave tool allocation, PBAE, ranking, confidence, and final-answer
selection immediately. Exact structural coverage also changes scheduling so a potential witness is
verified before tools are spent on a candidate it may eliminate.

The release also binds the full admitted typed payload with an integrity digest, reuses safe bounded
parsing for witness expressions, separates evidence records from real tool executions, and reports
PBAE provider invocations, API requests, successes, failures, and token exhaustion independently.
The optional LLM devil advocate now returns one concise structured attack in one non-repaired call.
See [`HOTFIX_V0.11.9_RU.md`](HOTFIX_V0.11.9_RU.md) and
[`MRA_v0.11.9_GLOBAL_CANDIDATE_LIFECYCLE_RU.md`](MRA_v0.11.9_GLOBAL_CANDIDATE_LIFECYCLE_RU.md).

## v0.11.8 general Proof by Absence Engine

Completeness search is now a generic post-candidate subsystem rather than a task-specific
functional-equation pipeline. `InvariantMiner` applies isolated CPU-only SymPy operators,
`AdversarialSelfDebate` turns five devil's-advocate attacks into auditable proof obligations, and a
`ConstraintPropagationGraph` mirrors verified implications into the canonical `ProofDAG`.

A finite debate, a graph cycle, sampled checks, or a persuasive invariant cannot create
completeness. Closure requires an explicit domain-exhaustive/complement-empty symbolic or formal
certificate, and the terminal ProofDAG node depends only on verified mathematical and audit nodes.
Stage-local token and timeout policies bound the optional maximal-profile LLM debate; research mode
remains CPU-only. See [`HOTFIX_V0.11.8_RU.md`](HOTFIX_V0.11.8_RU.md) and
[`MRA_v0.11.8_PROOF_BY_ABSENCE_RU.md`](MRA_v0.11.8_PROOF_BY_ABSENCE_RU.md).

## v0.11.7 structured candidate protocol and constraint soundness

Synthesis LLM calls now return task-specific structured candidates directly. Functional-equation
roles must provide a typed `function_family_set`; find-all roles provide an integer set; optimization
roles provide a formula. The production path is now JSON schema -> Pydantic validation -> one
`TypedCandidate` materialization. Free-text family parsing remains only as an explicit legacy path,
and swarm roles never spend a second API call repairing their own rejected output.

Semantic conventions are carried by benchmark cases and included in problem/evidence identity. The
cyclic functional-equation fallback now distinguishes affine and through-origin meanings of
"linear": the latter includes nonzero constant solutions. Parameter constraints are normalized
before identity and execution, fixed parameters are substituted, exact rational samples are used,
and symbolic refutation requires a constraint-satisfying witness whenever a residual depends on
parameter restrictions. The audit also closed domain-totality, joint-constraint satisfiability,
function-binder normalization, exact-residual serialization, and partial-batch provenance gaps. See
[`HOTFIX_V0.11.7_RU.md`](HOTFIX_V0.11.7_RU.md).

## v0.11.6 typed candidate trust boundary and source-derived policy

Synthesis answers now cross one typed admission boundary exactly once. The resulting
`TypedCandidate` is the only representation used for semantic identity, evidence ownership,
verification, ranking, and reporting. Free-form answer text is no longer re-parsed independently by
downstream tools, so a candidate cannot be marked executable by one layer and rejected by another.

Verifier policy is derived from the immutable original problem, not from LLM-produced assumptions,
extra obligations, or adapter hints. Functional-family parsing is fail-closed, alpha-normalizes
variables and parameters, preserves parameter constraints, and checks whether allowed parameter
values can degenerate a nominally nonlinear family into an affine or through-origin linear member.
Refuted candidates are removed from the viable frontier while remaining auditable, and unsupported
typed families stop without paid prose-only revisions. Swarm generation has an independent
stage-local reasoning policy (`medium` by default) to reduce JSON token exhaustion while leaving
other reasoning stages unchanged. See [`HOTFIX_V0.11.6_RU.md`](HOTFIX_V0.11.6_RU.md).

## v0.11.5 semantic research objects and executable frontier

Synthesis candidates now have a typed semantic identity shared by hypothesis generation, swarm
deduplication, revisions, and deterministic evidence reuse. Equivalent answers such as `{3}`,
`N=3`, and `3` remain one mathematical candidate while retaining every contributing agent, proof
route, witness, and source. Iteration stops with `evidence_frontier_saturated` when all currently
compatible typed actions have run, instead of paying for prose-only revisions.

Token-limited DeepSeek batches can recover only complete schema-valid members without a retry.
Provider telemetry is correlated to swarm roles with a logical context id propagated through
`asyncio.to_thread`, not an unreliable OS-thread comparison. Windows JSON-over-stdio is fixed to
UTF-8 and benchmark JSONL accepts a UTF-8 BOM. See
[`HOTFIX_V0.11.5_RU.md`](HOTFIX_V0.11.5_RU.md).

## v0.11.4 evidence channels and contract-aware routing

DeepSeek structured calls now recover a JSON answer from `reasoning_content` only when the normal
`content` channel is empty and the recovered object validates against the exact requested schema.
The provider records which answer channel was used and distinguishes empty content from token-limit
exhaustion; it never promotes raw reasoning or `str(message)` into agent logic.

Synthesis reports now separate candidate validity from answer completeness. For example, a
functional family can retain `SYMBOLIC` validity confidence while the overall classification remains
`unresolved` because completeness is still unproved. Tool selection is governed by one central
`ResearchContract` policy used by generation, compute allocation, and execution, so functional
equations and optimization candidates no longer waste budget on incompatible generic tools. See
[`HOTFIX_V0.11.4_RU.md`](HOTFIX_V0.11.4_RU.md).

## v0.11.3 executable answer-synthesis contracts

IMO tasks such as `find all`, `determine the minimum`, and functional equations are no
longer treated as if the original question were already a theorem hypothesis. A deterministic
`ProblemDecomposer` now creates a typed research contract, the LLM must provide a concrete
answer candidate and all required proof obligations, and question echoes are rejected before
they can enter verification.

The first supported synthesis adapters cover the three 2021 IMO Shortlist canary shapes:

- floor-sum parameter classification, with exact bounded enumeration and listed-candidate checks;
- permutation floor-sum minimization, with exact assignment dynamic programming on bounded `a`;
- a cyclic functional equation, with exact symbolic verification of cubic candidate families while
  leaving completeness explicitly unresolved.

Evidence is obligation-aware: a symbolic check of one direction cannot promote an entire
classification, and bounded discovery remains `SAMPLED_TESTS`. Swarm deadlines are coupled to
provider timeouts and running workers are joined, preventing timed-out SDK calls from leaking API
spend into later stages. See [`HOTFIX_V0.11.3_RU.md`](HOTFIX_V0.11.3_RU.md).

## v0.11.2 architecture profiles and truthful benchmarks

The benchmark CLI no longer relies on scattered opt-in environment flags. It has coherent
architecture profiles:

- `legacy`: conservative compatibility mode;
- `research`: iterative refinement, positive and negative memory, hierarchical-dual proof search,
  lemma invention/retrieval/stress/schema guidance, PersonalMathlib, verification cascade, and
  hash-chain audit;
- `maximal`: the research profile plus the hypothesis swarm.

`math-research-benchmark` defaults to `research`; the one-task CLI keeps `legacy` as its default so
existing scripts do not unexpectedly spend more API budget. Benchmark reports now retain each
agent answer and diagnostic report. Cases marked `evaluation_mode=telemetry_only` are never counted
as passes merely because their expected level is `UNCHECKED`.

```bash
math-research-benchmark benchmarks/imo_canary_3.jsonl \
  --architecture-profile maximal \
  --state-dir state/imo-canary \
  --case-report-dir results/imo-canary-cases
```

DeepSeek-compatible endpoints that explicitly document effort levels can be tested with
`--deepseek-reasoning-effort low|medium|high|max`. The argument is omitted by default. See
[`HOTFIX_V0.11.2_RU.md`](HOTFIX_V0.11.2_RU.md).

## v0.11 research operating system

The project now also supports persistent open-problem research rather than only one-shot
`prove that ...` runs:

- verified lemma-frontier expansion;
- cross-domain literature analogies that produce falsifiable hypotheses;
- persistent open-problem workspaces with frontier nodes, edges, plans, and checkpoints;
- adversarial necessity analysis that separates logical implication from current-plan bottlenecks;
- persistent exact Lean tactic-prefix caching across runs.

See [`docs/FRONTIER_OPEN_RESEARCH_RU.md`](docs/FRONTIER_OPEN_RESEARCH_RU.md) and
[`docs/FIELD_TEST_GUIDE_RU.md`](docs/FIELD_TEST_GUIDE_RU.md).

The first loop is deliberately narrow:

```text
problem text
-> ProblemSpec
-> optional positive-strategy + negative-pattern recall (priors only)
-> linear or bounded-swarm candidate hypotheses
-> optional EVI/UCB compute allocation
-> counterexample -> bounded sample -> symbolic -> critic gate -> Lean cascade
-> verifier + epistemic competition
-> critic / optional revise loop
-> positive-strategy and failure-pattern write gates
-> Markdown report
```

## Install

```bash
python -m pip install -e ".[dev]"
# OpenAI-compatible DeepSeek adapter:
python -m pip install -e ".[deepseek,dev]"
```

## Run

```bash
python -m math_research_agent.app.cli "Prove that n^3 - n is divisible by 6 for every integer n."
```

Open-problem workspace:

```bash
math-research-open-problem --workspace ./state/open.sqlite init \
  --id demo --title "Research map" \
  --statement "n^3 - n is divisible by 6 for every integer n" \
  --domain number_theory

math-research-open-problem --workspace ./state/open.sqlite run \
  --problem-id demo --max-actions 4
```

## DeepSeek-compatible LLM

```bash
export DEEPSEEK_API_KEY='...'
export DEEPSEEK_MODEL='exact-current-model-id'
math-research-agent \
  "Prove that n^3 - n is divisible by 6 for every integer n." \
  --llm-provider deepseek \
  --deepseek-model "$DEEPSEEK_MODEL"
```

The repository does not hard-code a changing vendor model alias or price. See
[`docs/DEEPSEEK_BENCHMARK_RU.md`](docs/DEEPSEEK_BENCHMARK_RU.md).

## Test

```bash
python -m pytest -q
python -m ruff check .
python scripts/test_inventory.py
math-research-smoke --profile default --repeat 3 --sla-ms 1000
```

## Operational status

- The one-task CLI defaults to deterministic `legacy`; benchmark mode defaults to the coherent `research` profile and records exactly which subsystems are active.
- Runtime reports include per-stage latency, tool calls, event volume, audit writes, and total
  elapsed time.
- The bounded swarm is genuinely concurrent, but its scope is hypothesis generation rather than
  parallel tool execution. Reports expose observed concurrency and wall time.
- Strategy/failure memories use fixed embeddings. They do not rebuild TF-IDF/SVD on insertion;
  bulk writes use batch embeddings and one SQLite transaction.
- Exact cosine ranking remains candidate-limited after SQL filters. An ANN backend is still a
  future adapter for 100K+ records.
- `LeanCLIProofChecker` invokes a real Lean executable. The package now supports a proof-term file
  or a vendor-neutral local prover command, but Lean/Mathlib are still external dependencies.
- Audit JSONL writes can be buffered; HMAC and `fsync` remain opt-in.
- The DeepSeek adapter requires an explicit current model id, reports token/request usage, and
  never treats reasoning output as verifier evidence. A live API is not bundled.

See [`docs/QUICKSTART_RU.md`](docs/QUICKSTART_RU.md) for one-task execution, real Lean,
memory configuration, tool registration, audit verification, and smoke tests. See
[`docs/OPERATIONAL_VALIDATION_RU.md`](docs/OPERATIONAL_VALIDATION_RU.md) for the measured risk
review and remaining limits. DeepSeek setup, formal gating, repeated benchmarks, and cost controls
are documented in [`docs/DEEPSEEK_BENCHMARK_RU.md`](docs/DEEPSEEK_BENCHMARK_RU.md).

## Verification levels

The verifier reports evidence strength separately from the final claim verdict:

- `0 UNCHECKED`: no reliable evidence.
- `1 LLM_ONLY`: model-only reasoning, not proof.
- `2 SAMPLED_TESTS`: bounded or sampled tool support.
- `3 BOUNDED_EXHAUSTIVE`: exhaustive over an explicit finite domain.
- `4 SYMBOLIC`: symbolic algebra or deterministic mathematical argument.
- `5 FORMAL`: machine-checkable formal proof.

`SYMBOLIC` is not `FORMAL`. The MVP must not report a machine-checkable proof unless a
formal checker is actually integrated and returns one.

## MVP status

Implemented:

- Pydantic v2 schemas for problems, hypotheses, experiments, verifier output, critic reports,
  and final reports.
- Deterministic problem analyzer, strategy selector, and hypothesis engine.
- Bounded integer checks, bounded counterexample search, and small-modulus residue-class
  symbolic support for univariate integer polynomial divisibility.
- Controlled tool failures and timeout conversion into structured experiment results.
- Epistemic arena scoring with rolling averages, evidence decay, adaptive margins, immediate
  refutation on validated counterexamples, and conservative deprecation.
- Critic checks that prevent sampled tests from being reported as proof.
- CLI and Markdown report generation.
- Optional structured LLM dependency injection with deterministic fallback.
- Optional Lean 4 formal proving adapter with an independent checker gatekeeper.
- Typed tool registry, bounded critic/revise loop, benchmark harness, and tamper-evident audit chain.
- Optional bounded hypothesis swarm with isolated role-specific agents and deterministic fallback.
- Typed competition rounds that rank evidence without assigning truth.
- Hybrid SQLite + vector memory for previously successful strategies, with pluggable embedders.
- Structured negative knowledge with rule-based failure generalization and hybrid retrieval.
- EVI/UCB budget allocation with bounded exploration and a critic-gated verification cascade.
- Per-stage runtime instrumentation and a ten-case deterministic end-to-end smoke harness.
- Batch strategy/failure memory writes and native batch embedding support.
- Lean environment probing, static proof replay, and a vendor-neutral subprocess prover adapter.
- Configurable buffered audit persistence.
- OpenAI-compatible DeepSeek provider with bounded concurrent transport, Pydantic JSON contracts,
  usage telemetry, request caps, and deterministic fallback through the existing DI path.
- Repeated benchmark attempts, raw-formal baseline, and caller-priced token cost estimation.

Not bundled:

- Prover model weights, hosted inference service, Lean 4, or Mathlib project.
- Web UI.
- Large-scale prover-model training, distributed RL, or bundled model weights. Small CPU policy/value and Lean-critic training utilities are included.
- Heavy orchestration frameworks.
- An HNSW/FAISS backend; the current persistent store uses SQL pre-filtering plus exact cosine
  ranking and exposes a protocol for a future ANN adapter.

## Optional architecture layers

The deterministic linear path remains the default. Additional layers are dependency-injected
and feature-flagged:

- Structured LLM analysis/strategy/hypothesis proposals with Pydantic validation and rule-based
  fallback.
- Three to five competing LLM hypotheses.
- Iterative critic/revise cycles with hard iteration, experiment, and wall-time budgets.
- Pluggable formal proof candidate generation plus an independent Lean 4 checker gatekeeper.
- Typed tool registry and optional SHA-256/HMAC tamper-evident event chain.
- Verification-level-specific benchmark reports for external miniF2F/Formal Conjectures subsets.
- Bounded parallel hypothesis generation with role isolation and per-agent Pydantic validation.
- Persistent successful-strategy memory with external embedding DI and structured filters.
- Persistent anti-pattern memory; retrieved failures are planning priors and never verifier evidence.
- Compute-unit accounting and per-level benchmark cost metrics for threshold calibration.

See [`docs/ARCHITECTURE_NEXT_STEPS_RU.md`](docs/ARCHITECTURE_NEXT_STEPS_RU.md) for the formal,
DI, iteration, benchmark, registry, and audit layers. See
[`docs/SWARM_AND_STRATEGY_MEMORY_RU.md`](docs/SWARM_AND_STRATEGY_MEMORY_RU.md) for the swarm,
competition, and memory implementation. See
[`docs/NEGATIVE_KNOWLEDGE_AND_CASCADE_RU.md`](docs/NEGATIVE_KNOWLEDGE_AND_CASCADE_RU.md)
for anti-pattern memory, EVI/UCB allocation, and the verification cascade.

### Formal adapter example

```python
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.formal.checker import LeanCLIProofChecker
from math_research_agent.formal.provider import OpenAICompatibleFormalProver

prover = OpenAICompatibleFormalProver(
    endpoint="http://localhost:8000/v1",
    model="deepseek-ai/DeepSeek-Prover-V2-7B",
)
checker = LeanCLIProofChecker(
    command=("lake", "env", "lean"),
    project_dir="/path/to/lean-mathlib-project",
)
agent = MathResearchAgent(
    AgentConfig(formal_enabled=True),
    formal_prover=prover,
    lean_checker=checker,
)
```

A prover response never establishes truth. `VerificationLevel.FORMAL` is emitted only when the
injected Lean checker accepts the exact assembled theorem and proof term.


### Swarm and strategy-memory example

```python
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.core.schemas import VerificationLevel
from math_research_agent.memory.embedding import MathNormalizedHashEmbedder

agent = MathResearchAgent(
    AgentConfig(
        swarm_enabled=True,
        swarm_agent_count=4,
        swarm_max_concurrent=2,
        strategy_memory_enabled=True,
        strategy_memory_path="./data/strategy_memory.sqlite3",
        strategy_memory_min_write_level=VerificationLevel.SYMBOLIC,
    ),
    embedding_provider=MathNormalizedHashEmbedder(dimensions=384),
)
```

For production semantic retrieval, install `.[memory]` and inject
`SentenceTransformerEmbedder` or another `EmbeddingProvider`. Retrieved records are planning
hints only and never count as evidence for the current claim.


### Negative knowledge and compute-cascade example

```python
from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig

agent = MathResearchAgent(
    AgentConfig(
        negative_knowledge_enabled=True,
        negative_knowledge_path="./data/failure_patterns.sqlite3",
        verification_cascade_enabled=True,
        compute_budget_units=128,
        budget_exploration_epsilon=0.10,
        formal_min_confidence=0.70,
    )
)
```

The default linear path is unchanged. In cascade mode, a universal claim is falsified cheaply
before stronger checks are considered. A bounded integer window remains `SAMPLED_TESTS`; it is
never promoted to a universal proof. Lean is attempted only after symbolic support and a clean
critic gate, and only Lean acceptance can emit `FORMAL`.


## Dual and hierarchical verified proof search (v0.9)

The optional proof-search layer now supports four modes:

- `single`: one transposition-aware PUCT proof DAG;
- `dual`: alternating proof and refutation PUCT sessions with a verified certificate bus;
- `hierarchical`: a high-level sketch DAG whose subgoals are solved independently;
- `hierarchical-dual`: hierarchical subgoals plus proof/refutation search on each supported claim.

LLM sketches and invented lemmas are planning proposals only. A lemma is admitted only after an
independent deterministic environment proves it. Counterexamples are exchanged only after concrete
validation. Search can emit `SYMBOLIC` evidence, while `FORMAL` remains reserved for the existing
real Lean checker.

```powershell
math-research-agent `
  "Prove that n^3 - n is divisible by 6 for every integer n." `
  --proof-search-mode hierarchical-dual `
  --proof-search-lemma-invention `
  --proof-search-iterations 128 `
  --proof-search-timeout 30 `
  --proof-search-max-modulus 128 `
  --personal-mathlib ".\state\personal_mathlib.sqlite" `
  --profile
```

The personal library stores independently revalidated symbolic certificates and Lean-accepted
formal source as different epistemic levels. Proof compression mines repeated verified action
subsequences as search macros; it does not silently turn recurring traces into theorems.

```powershell
math-research-compress-proofs `
  ".\state\personal_mathlib.sqlite" `
  --min-occurrences 3 `
  --min-steps 2 `
  --max-steps 6 `
  --output ".\state\proof_macros.json"
```

Reflective curriculum generation uses one bounded verified search run per candidate and classifies
it as too easy, frontier, deferred, invalid, or duplicate. Only frontier traces are selected for
policy/value training.

```powershell
math-research-curriculum `
  --episodes 1000 `
  --seed 0 `
  --min-iterations 8 `
  --max-iterations 128 `
  --search-budget 512 `
  --output ".\datasets\curriculum.jsonl"
```

Other CPU tools remain available:

```powershell
math-research-conjectures --expressions 2000 --output conjectures.jsonl
math-research-train-search audit.jsonl --output-dir models
```

See `docs/DUAL_HIERARCHICAL_SELF_IMPROVEMENT_RU.md` for the v0.9 architecture and
`docs/ALPHAZERO_PROOF_SEARCH_RU.md` for the v0.8 DAG/PUCT foundation.

## Lemma actions, schema mining, and real Lean tactic-state search (v0.10)

Verified PersonalMathlib entries are now executable PUCT actions. Text similarity only proposes
candidates; structural unification and fresh certificate replay are required before an
`invoke_lemma:*` action can resolve a proof state. Invented lemmas pass a separate adversarial
refutation and independent-proof stage, with deterministic weakening for supported divisibility
claims.

Repeated verified traces can be mined into parameterized `ProofSchema` records. Schemas influence
PUCT priors and hierarchical sketch generation, but never count as verifier evidence.

```powershell
math-research-mine-schemas `
  ".\state\personal_mathlib.sqlite" `
  --min-occurrences 3 `
  --min-distinct-problems 3 `
  --output ".\state\proof_schemas.json"
```

The formal layer includes a real batch Lean tactic-state bridge. PUCT explores safe tactic
prefixes; unresolved states are inspected through an explicit diagnostic source, while a terminal
proof is accepted only when Lean accepts the exact placeholder-free theorem source. The exact
proof term is then checked again by the normal `FormalProofTool` gate.

```powershell
math-research-agent `
  "Prove that n - n is divisible by 1 for every integer n." `
  --lean-proof-search `
  --lean-command "lake env lean" `
  --lean-project-dir ".\lean_project" `
  --lean-search-tactic "intro n" `
  --lean-search-tactic "omega" `
  --personal-mathlib ".\state\personal_mathlib.sqlite"
```

Lean tactic attempts can train a small CPU rejection critic. The critic only adjusts search priors
and cannot reject a theorem or assign `FORMAL`.

```powershell
math-research-train-lean-critic `
  ".\audit\lean_attempts.jsonl" `
  --output ".\models\lean_critic.json"
```

See [`docs/LEMMA_ACTIONS_SCHEMA_LEAN_BRIDGE_RU.md`](docs/LEMMA_ACTIONS_SCHEMA_LEAN_BRIDGE_RU.md)
for the soundness gates, data model, CLI, and remaining domain-coverage limits.

## NVIDIA NIM

Use `--llm-provider nvidia-nim` for NVIDIA NIM and OpenAI-compatible endpoints.
Specify the exact model ID. For details and benchmark commands, see
[`docs/NVIDIA_NIM_RU.md`](docs/NVIDIA_NIM_RU.md).

## License

Released under the [MIT License](LICENSE).
