# Changelog

## 0.12.2 - Closure trust-boundary hardening

- Fixed a soundness bug where `positive`/`negative`/`nonnegative`/`nonpositive` numeric domains were collapsed to their base integer/real domain.
- Split conservative necessary-condition IR from fully-covered source IR; only the latter may verify candidate sufficiency or synthesize a complete finite candidate.
- Bound closure evidence to source text plus authoritative semantic conventions/research contract through `problem_binding_digest`.
- Persist authoritative `semantic_conventions` and `problem_identity` at hypothesis admission; symbolic reconstruction now fails closed on drift.
- Centralized trusted obligation-level admission and blocked ERROR/counterexample/raw-level laundering into claim verification.
- Hardened PBAE eligibility so absence closure cannot be the first positive evidence for a candidate.
- Hardened cross-candidate witnesses while preserving exact local optimization-point evidence with explicit exhaustive-inner-domain certificates.
- Replaced general integer-root discovery through `solveset` with bounded rational-polynomial `ground_roots`.
- Added AST/depth/exponent/coefficient resource guards before SymPy polynomial construction.
- Added regression/fault-injection, differential v0.12.1→v0.12.2, 40-case metamorphic domain/source-coverage, canary-scope, installed-wheel, compile/import and packaging checks.
- No external LLM/API calls were used for the v0.12.2 hardening gate.
- Scope remains explicit: this does not solve the original floor-sum, permutation, or functional-equation completeness bottlenecks.

## 0.12.1 - Industrial closure hardening and scope correction

- Corrected the release scope: industrial closure does not solve the three development IMO
  completeness bottlenecks (floor/sum, permutation optimization, arbitrary function families).
- Added a default-production capability-delta path for conjunctions of source-bound univariate
  polynomial equalities so the Gröbner backend is exercised without disabling the older exact
  univariate miner. Candidate discovery is explicitly non-evidence; symbolic sufficiency and PBAE
  complement closure remain separate obligations.
- Added an independent univariate gcd/square-free divisibility verifier for every proof-producing
  Gröbner result. Backend/checker disagreement fails closed.
- Bound exact solver promotion to immutable source digest, full typed-candidate digest, and exact IR
  digest; verified invariant constraints now require matching source and variable provenance.
- Hardened worker/process limits for relation counts, coefficient sizes, candidate sizes, literal
  digit counts, input bytes and basis previews.
- Made setuptools package discovery explicit (`math_research_agent*` only), preventing source-only
  `evidence/`, `benchmarks/`, or `tests/` directories from becoming accidental wheel packages.
- Strengthened held-out evaluation governance with a packaged development-problem registry,
  mandatory authoritative-index agreement for trust-ready external slices, duplicate upstream-id
  rejection, and development manifests explicitly marked non-training.
- Propagated benchmark provenance into agent/audit state. Benchmark runs are non-training by
  default, and the learning trace loader quarantines `training_eligible=false` and known
  development-problem transitions unless an explicit override is requested.
- Added production E2E, randomized differential, metamorphic, worker-isolation, stale-certificate,
  cross-module lifecycle and three-canary scope regressions.

## 0.12.0 - Industrial completeness closure

- Added a conservative algebraic constraint IR and delegated finite candidate-complement closure
  to mature solver backends rather than a custom fixed-point inference engine.
- Added a SymPy Gröbner unit-ideal backend with Rabinowitsch disequality encoding. Only complex
  UNSAT/unit-ideal results promote completeness; non-unit/SAT-like outcomes are diagnostics only.
- Isolated Gröbner computation in a killable standalone Python subprocess. The proof-producing
  boundary carries exact rational coefficient vectors, not reparsed expression strings, and bounds
  basis previews while retaining a digest.
- Added an optional Z3 SMT backend (`.[smt]`) for integer/real inequalities and verified modular
  constraints. Only `unsat` produces evidence; models and `unknown` never auto-promote.
- Bound solver domains to the actual source-quantified variable and fixed source-first search
  variable extraction, including `n in Z`, `n ∈ Z`, and LaTeX membership syntax.
- Added a shared exact-closure deadline so Gröbner and SMT consume one budget bounded by the
  remaining PBAE stage time rather than multiplying sequential timeouts.
- Added backend diagnostics/metrics/audit/reporting for closed, timeout, error and unavailable
  outcomes, while preserving independent ProofDAG support certificates when more than one exact
  route exists.
- Added a held-out miniF2F/PutnamBench completeness-slice validator requiring non-training splits,
  upstream identifiers, authoritative text hashes, and no exact/near overlap with development
  canaries. No synthetic external benchmark rows are shipped.

## 0.11.9 - Global candidate lifecycle and cross-candidate evidence

- Added `CandidateContradictionPropagator`, a general synthesis-layer entailment stage that carries
  exact existential witnesses across competing typed candidates and creates zero-cost, auditable
  counterexamples to incomplete answer sets.
- Added conservative containment certificates for integer sets, function-family sets and exact
  parameter specializations, parameter-free symbolic functions, and pointwise formula witnesses.
  Sampled survival, syntactic inequality, and unsupported parameter systems remain non-evidence.
- Integrated contradiction propagation after each verification result, before PBAE, and after formal
  verification. Refuted candidates are excluded from allocation, PBAE, ranking, final answers, and
  confidence promotion while their evidence remains in the audit trail.
- Added exact structural-coverage scheduling so a candidate able to produce a witness against a
  narrower candidate is verified first. Epsilon exploration cannot spend tools across an unresolved
  lifecycle dependency; the scheduling hint itself never becomes mathematical evidence.
- Hardened `TypedCandidate` integrity with a digest of the complete admitted derived object and
  deterministic reconstruction for pre-v0.11.9 stored states. Cross-candidate witness expressions
  reuse the bounded typed-admission parser and source-candidate membership is verified.
- Reworked PBAE LLM accounting into provider invocations, actual API requests, successful requests,
  failed requests, and token-exhausted requests, including response-format fallback and preflight
  failure cases.
- Replaced open-ended PBAE LLM debate output with one concise three-field attack schema, one request
  maximum, no repair, low reasoning effort, and a bounded 768-token stage cap.
- Split evidence-record accounting from actual tool execution and added explicit derived-evidence
  and cross-candidate-refutation metrics.

## 0.11.8 - General Proof by Absence Engine

- Added one post-candidate `ProofByAbsenceEngine` for completeness, necessity, and global-bound
  obligations instead of a functional-equation-specific pipeline.
- Added a CPU-only `InvariantMiner` with isolated diagnostics for candidate complements,
  target-side integrality/modular constraints, conservative exact univariate solving, functional
  substitutions/difference elimination/degree residuals, and finite-bijection/floor invariants.
- Added active `AdversarialSelfDebate`: five deterministic attacks in research mode and at most one
  bounded structured LLM augmentation in maximal mode. Attacks are obligations, never confidence
  votes, and a finite debate cannot create proof closure.
- Added a `ConstraintPropagationGraph` mirrored into the canonical `ProofDAG`. Terminal closure
  requires an explicit complement-empty symbolic/formal certificate and only verified dependencies;
  graph cycles, dangling references, and unverified nodes fail closed.
- Hardened exact-evidence composition: runtime errors, negative claim support, counterexamples,
  insufficient experiment levels, and non-universal symbolic labels cannot close completeness.
- Added source-owned `target_equality_integer_side` semantics so an unrelated floor elsewhere in a
  problem cannot justify a modular inference about another equality.
- Added stage-local LLM request timeouts that can only lower provider timeouts, including DeepSeek,
  NVIDIA NIM, and Ollama support. Exact closure suppresses unnecessary paid LLM debate.
- Added safe bounded SymPy source parsing, topological invariant dependency assembly, per-operator
  failure isolation, and structured LLM attempt/request/error telemetry.
- Added 30 focused PBAE/provider hardening regressions. Full offline suite: 264 passed, 4 opt-in
  external tests skipped. Deterministic IMO canary remains honestly partial at levels 2 / 2 / 4,
  with zero API requests and no false completeness promotion.

## 0.11.7 - Structured candidate protocol and constraint-sound execution

- Replaced production free-text synthesis answers with task-specific discriminated JSON schemas.
  Functional equations, finite find-all tasks, optimization tasks, and classifications expose only
  candidate shapes supported by their deterministic executors.
- Made structured materialization authoritative. The text parser is legacy-only, partial valid
  batches retain their candidates while recording rejected members, and invalid swarm roles use one
  provider call followed by deterministic fallback rather than per-role repair requests.
- Added source-owned semantic conventions to benchmark cases, `ProblemSpec`, problem identity, and
  reports. The cyclic functional fallback now includes nonzero constants exactly when
  `linear_function=through_origin` and excludes them for the affine convention.
- Canonicalized fixed parameters before identity and execution, including singleton intervals such
  as `c>=0, c<=0`. Syntactically different but mathematically identical families now deduplicate.
- Added exact, constraint-aware parameter sampling for rational equalities, distant intervals, and
  exclusions; removed integer truncation of rational functional-equation residuals and made all
  witnesses JSON-safe without losing exactness.
- Hardened symbolic function-family verification. A nonzero constraint-sensitive residual is not a
  refutation unless an exact admitted parameter/substitution witness is found; otherwise symbolic
  judgment is withheld.
- Fixed joint satisfiability checks for parameter-degeneracy side conditions. Linked solutions such
  as `p0=-p1` are checked against the whole constraint conjunction, not one unresolved inequality at
  a time.
- Added conservative R->R totality admission for the current functional-family adapter. Unproved
  partial-domain expressions such as `1/x`, `sqrt(x)`, `log(x)`, and `tan(x)` are rejected instead of
  being silently treated as total real functions.
- Alpha-normalized the unknown function name to the source binder, preserved structured proposal
  provenance during semantic merges, removed a duplicate schema field, and added explicit empty-set
  candidate execution.
- Added 23 focused v0.11.7 regressions. Full offline suite: 234 passed, 4 opt-in external tests
  skipped. Deterministic IMO canary: levels 2 / 2 / 4, one semantic candidate and two tool calls per
  case, zero API requests, `evidence_frontier_saturated` for all three cases.

## 0.11.6 - Typed candidate trust boundary and source-derived policy

- Added a single `TypedCandidate` admission boundary shared by candidate validation, semantic
  identity, evidence ownership, deterministic execution, ranking, and reporting. Downstream tools
  no longer reinterpret free-form candidate text.
- Added fail-closed typed function-family parsing with implicit multiplication support,
  alpha-normalization of variables and parameters, constraint-sensitive identity, bounded
  expression complexity, and source-digest integrity checks.
- Moved task classification, side-condition meaning, synthesis-adapter selection, and required proof
  obligations behind source-derived deterministic policy. LLM assumptions, extra obligations, and
  structured adapter hints remain provenance only and cannot change verifier behavior.
- Added symbolic parameter-degeneracy checks. A family such as `p*x^2` no longer passes a
  nonlinearity side condition merely because its generic polynomial degree is two; allowed
  parameter values and constraints are considered.
- Added obligation-aware candidate ranking and status. Partial synthesis candidates remain
  `TESTING`, stronger obligation coverage outranks prose score, and refuted/deprecated candidates
  are excluded from the final answer while retaining their counterexamples in the audit trail.
- Hardened executable-frontier control flow: decisive candidate counterexamples short-circuit later
  checks, nonterminal failures are not cached as evidence, all-refuted sets stay open for a new
  answer, and unsupported typed families stop as `unsupported_claim_family` instead of triggering
  paid prose revisions.
- Added stage-local LLM request policy propagated across async/thread boundaries. Swarm reasoning
  defaults to `medium`, independently of a higher global provider effort, and the actual policy,
  effort, and token cap are recorded in provider diagnostics.
- Added 19 focused lifecycle/trust-boundary regressions and expanded the full offline suite to
  211 passed with 4 opt-in external tests skipped. The deterministic three-case IMO canary remains
  levels 2 / 2 / 4 with zero API requests and two tool calls per case.

## 0.11.5 - Semantic candidate identity and executable frontier

- Replaced prose-level synthesis identity with one typed semantic candidate identity shared by
  generation, swarm, revision deduplication, and evidence ownership. Equivalent answer syntax now
  collapses before verification while alternative routes and provenance remain attached.
- Added a run-local deterministic evidence cache keyed by problem, semantic candidate, and typed
  request. Alias hypotheses reuse provenance-linked evidence without another tool execution.
- Added an executable-frontier stop condition. When a candidate has positive evidence and no
  compatible unattempted action, iterative refinement stops before a prose-only LLM revision.
- Added narrow, no-retry recovery of complete Pydantic list members from token-truncated JSON
  batches. Incomplete or invalid members remain fail-closed.
- Added logical LLM call contexts propagated through `asyncio.to_thread`, allowing concurrent swarm
  diagnostics to be attributed to the correct role rather than guessed from OS thread ids.
- Fixed the Windows UTF-8 JSON-over-stdio boundary for subprocess formal provers and accepted BOM
  JSONL manifests with `utf-8-sig`.
- Controlled swarm reproducer: semantic candidates 3 -> 1, tool executions 8 -> 2, provider calls
  7 -> 5, with the same answer/evidence. Full offline suite: 192 passed, 4 external tests skipped.

## 0.11.4 - Evidence-channel recovery, confidence profiles, and contract routing

- Proved the DeepSeek swarm failure path with a regression reproducer: the provider extracted
  `reasoning_content` but parsed only `message.content`, so an empty answer channel produced the
  SHA-256 digest of the empty string even when a non-empty reasoning channel existed.
- Added schema-gated JSON recovery from `reasoning_content` only when `content` is empty. The
  provider scans balanced JSON objects in one pass and accepts only an object that validates against
  the exact requested Pydantic schema. Raw reasoning and `str(message)` are never promoted blindly.
- Added answer-source, content length, reasoning length, finish-reason, and token-exhaustion
  diagnostics so an answer-channel mismatch can be distinguished from max-token exhaustion.
- Proved that the zero confidence was not caused by multiplication over obligations: the report
  writer hard-coded every `UNRESOLVED` result to `0.0`. Reports now separate candidate validity,
  answer completeness, and per-obligation confidence; an unresolved but symbolically verified
  candidate retains its real validity evidence without claiming completeness.
- Added one authoritative `ResearchContract` routing policy shared by hypothesis generation, the
  EVI/UCB allocator, and the experiment runner. Top-level synthesis candidates can no longer spend
  budget on generic ParsedClaim tools that cannot consume their structured candidate schema.
- Added defense-in-depth tests for post-generation tool-list mutation and provider channel recovery.
  Full offline suite: 182 passed, 4 opt-in external tests skipped.

## 0.11.3 - Executable answer synthesis and obligation-aware verification

- Added deterministic task decomposition for proof, find-all, optimization, functional-equation,
  solve-equation, and classification tasks. Synthesis tasks now carry an explicit answer shape and
  required proof obligations instead of reusing the original question as a theorem claim.
- Extended structured hypothesis contracts with concrete answer candidates, candidate kinds,
  witnesses, structured adapter data, and explicit proof obligations. Question echoes and
  interrogative/non-executable candidates are rejected before tool routing.
- Added one bounded LLM contract-repair pass and deterministic candidate synthesis fallback. The
  three IMO canary shapes now produce concrete candidates rather than two copies of the question.
- Added candidate falsification and symbolic-check tools for the floor-sum classification,
  permutation minimum, and cyclic functional-equation canaries. Bounded evidence is never promoted
  to universal proof; functional-family satisfaction remains partial until completeness is proved.
- Added obligation-aware verification: the weakest required obligation controls the reported claim
  level, missing obligations keep a candidate unresolved, and validated candidate counterexamples
  refute the exact candidate.
- Fixed orchestration so zero evidence and missing executable candidates are blocking critic issues,
  and top-level theorem search no longer runs blindly on `find all`/`find minimum` questions.
- Fixed structural domain fallback ordering so permutations are classified as combinatorics and
  LaTeX functional equations as algebra before generic `integer` markers are considered.
- Fixed swarm deadline handling at the root: outer deadlines are coupled to the provider's bounded
  initial-plus-repair call budget, queued work is cancelled, running workers are joined, late valid
  results are retained, and no synchronous SDK call is left consuming API budget in the background.
- Added `--swarm-timeout` to agent and benchmark CLIs plus deadline/background-call telemetry.
- Added seven regression tests. Full offline suite: 178 passed, 4 opt-in external tests skipped.

## 0.11.2 - Architecture profiles and truthful IMO telemetry

- Added coherent `legacy`, `research`, and `maximal` architecture profiles. Benchmark mode now
  defaults to `research`, activating iterative refinement, strategy memory, negative knowledge,
  hierarchical-dual proof search, lemma invention/retrieval/stress/schema guidance,
  PersonalMathlib, verification cascade, and hash-chain audit as one tested bundle.
- Added explicit active-component and profile-integrity telemetry so major subsystems can no longer
  remain silently disabled during a benchmark run. `maximal` additionally enables the hypothesis
  swarm; formal verification remains opt-in behind a real Lean checker.
- Fixed telemetry-only benchmark semantics: cases marked `evaluation_mode=telemetry_only` are no
  longer counted as successful merely because `UNCHECKED >= UNCHECKED`. Pass-rate buckets now
  exclude unscored telemetry cases.
- Added full per-attempt agent reports to benchmark JSON, concise per-case summaries to benchmark
  Markdown, and separate per-case Markdown artifacts. The benchmark now preserves the actual final
  answer, proof-search outcome, stop reason, known gaps, and verifier details.
- Added automatic state-directory materialization for profile-managed stores and fixed
  `PersonalMathlib` so nested SQLite parent directories are created before connection.
- Added an explicit, opt-in DeepSeek `reasoning_effort` passthrough for endpoints documenting
  `low`, `medium`, `high`, or `max`; the existing default request shape remains unchanged.
- Added seven regression tests. Full offline suite: 171 passed, 4 opt-in external tests skipped.

## 0.11.0 - Frontier and open-problem research

- Added `LemmaFrontierExplorer` with certified divisibility-strengthening relations, adversarial
  refutation, independent proof admission, persistent frontier traces, and strict
  `SURVIVED_NOT_PROVED` handling.
- Added typed structural signatures and a cross-domain analogy engine over the dedicated
  literature index. Foreign-domain retrieval, structured adaptation proposals, falsification
  tests, and optional independent hypothesis stress tests are supported.
- Added a persistent SQLite `OpenProblemWorkspace` with frontier nodes, typed edges, research
  plans, events, bounded research cycles, and explicit proof/refutation checkpoints.
- Added `AdversarialForcer`, separating verified logical consequence from bottlenecks in the
  currently registered plan library and from verified alternative plans.
- Added `SQLiteLeanTacticCache` and `CachingLeanTacticDriver` so transposed exact tactic prefixes
  can be reused across PUCT runs without caching timeout/unavailable failures.
- Added `math-research-frontier`, `math-research-analogies`, and
  `math-research-open-problem` console commands plus a field-test guide.
- Added six new v0.11 tests. Full offline suite: 158 passed, 4 opt-in external tests skipped.
- Preserved epistemic boundaries: literature, analogy, failed refutation, plan centrality, and
  LLM confidence never establish truth.

## 0.10.0 - Lemma actions, adversarial lemma admission, proof schemas, and Lean tactic states

- Promoted verified PersonalMathlib lemmas to first-class bounded PUCT actions.
- Added structural unification, variable rebinding, fresh certificate replay, and per-lemma
  success/failure usage statistics; cosine similarity remains candidate generation only.
- Added adversarial invented-lemma stress testing with refutation search, validated
  counterexamples, negative-rejection reuse, independent minimal-context proof, and deterministic
  weakening for supported divisibility claims.
- Added parameterized proof-schema mining over verified traces with structural preconditions,
  observed parameters, distinct-problem thresholds, SQLite persistence, retrieval, PUCT prior
  guidance, and schema-aware hierarchical sketch prompts.
- Added a real batch Lean tactic-state bridge: PUCT explores tactic prefixes checked by Lean,
  diagnostic sources recover unresolved goals, and only exact placeholder-free source can terminate
  as proved.
- Added Lean-accepted PersonalMathlib theorem actions (`exact`/`apply`) while preserving strict
  SYMBOLIC/FORMAL separation.
- Added an explicit `sorry`/`admit` gate to formal candidates, assembled Lean source, and formal
  PersonalMathlib admission.
- Added a dependency-free CPU `LeanCriticMLP`, audit-trace loader, rejection-risk gate, model
  serialization, and training CLI. Neural predictions only adjust priors.
- Added `math-research-mine-schemas`, `math-research-lean-search`, and
  `math-research-train-lean-critic` entry points.
- Wired lemma retrieval, stress testing, schema guidance, Lean tactic search, and the Lean critic
  through the main and benchmark CLIs with bounded feature flags.
- Fixed benchmark repeated-attempt contamination detection so a CLI-supplied PersonalMathlib path
  is considered after configuration updates.
- Added eleven v0.10 tests covering lemma replay, weakening, schema mining, real-Lean boundary
  semantics, placeholder rejection, critic guidance, formal rechecking, and audit training events.

## 0.9.0 - Dual, hierarchical, and self-improving verified search

- Refactored PUCT into an interruptible `ProofSearchSession` with one-step execution and
  observable verified edge certificates while preserving the all-at-once compatibility wrapper.
- Added deterministic alternating proof/refutation search. The two sides exchange only validated
  counterexamples and verified necessary conditions through `SharedProofKnowledge`; contradictory
  terminal certificates quarantine the run as an error instead of selecting a convenient verdict.
- Added proof-DAG invalidation by explicit lemma dependency, including cascade pruning and an
  auditable invalidation certificate.
- Added a refutation environment with incremental residue scans, concrete witness validation, and
  proof-to-refutation focusing from prime-power necessary-condition certificates.
- Added hierarchical proof sketches with Pydantic DAG validation, topological execution, bounded
  revision, prime-power subgoals, and deterministic LCM certificate composition.
- Added abductive lemma invention. Heuristic or structured LLM candidates are never trusted:
  every admitted lemma must first be solved by an independent verified environment.
- Added polynomial-identity and divisibility-composition environments, keeping all proof-search
  results at `SYMBOLIC` unless the existing Lean checker separately accepts source.
- Added a SQLite personal math library with recomputation of symbolic certificates, source-hash
  binding for Lean results, strict SYMBOLIC/FORMAL separation, and formal-only Lean export.
- Added proof compression that mines repeated verified action subsequences as reusable macros
  without unsafely promoting recurring traces to theorems.
- Added reflective curriculum generation with deterministic synthetic divisibility tasks, novelty
  filtering, one bounded run per candidate, frontier-band selection, deferred storage, and JSONL
  traces suitable for policy/value training.
- Added `math-research-compress-proofs` and `math-research-curriculum` console commands, new agent
  and benchmark flags, richer Markdown reporting, and personal-library accounting.
- Added eight v0.9 integration tests, including plural necessary-condition exchange before the
  refutation turn. Full offline suite: 141 passed, 4 opt-in external tests skipped.
- Preserved honest scope: the generic engines are reusable, but current concrete verified
  environments cover polynomial divisibility, polynomial identities, and certificate composition;
  generic Lean proof-state transitions still require a Lean RPC/LeanDojo-class adapter.

## 0.8.0 - Verified proof-state search foundation

- Added a transposition-aware proof DAG with edge-local PUCT statistics, cycle avoidance,
  selected-path backpropagation, and explicit graph/time/depth/iteration budgets.
- Added a typed proof-search environment boundary and a deterministic univariate integer
  divisibility adapter that can emit SYMBOLIC evidence or a validated counterexample.
- Integrated optional proof search into the agent, reports, audit transitions, CLI, and benchmarks.
- Added a bounded symbolic conjecture generator with exact/numeric candidate separation.
- Added a defensive HTTPS arXiv Atom client and a dedicated SQLite literature index.
- Added dependency-free hashed policy/value baselines, trace extraction, legal-action masking,
  guided environments, and a bounded self-play training loop.
- Added 15 new tests; full offline suite: 133 passed, 4 external tests skipped.
- Documented honest scope: no generic Lean state transitions and no claim of universal IMO solving.

## 0.7.0 - NVIDIA NIM compatibility

- Added `NVIDIANIMProvider` over the hardened OpenAI-compatible transport.
- Added `--llm-provider nvidia-nim`, NVIDIA-specific key/model/base URL and tuning flags.
- Added provider-neutral benchmark metadata while retaining v0.6 report keys.
- Added mocked NVIDIA contract tests and an opt-in live NIM test.
- Kept the exact NIM model id mandatory; no moving model alias is assumed.
- Added `docs/NVIDIA_NIM_RU.md`.

## 0.6.0

- Added a production-oriented OpenAI-compatible `DeepSeekProvider` with explicit model ids,
  thread-safe sync transport for the existing swarm architecture, bounded concurrency, JSON
  contract extraction/validation, optional documented thinking payloads, and no default storage
  of reasoning content.
- Added cumulative API/token telemetry, reasoning/cache token accounting, response digests,
  malformed-response accounting, and provider-level request caps that forbid hidden SDK retries.
- Added reusable CLI wiring for DeepSeek and Ollama without accepting API keys in shell arguments.
- Added `LLMFormalProver`: the LLM may propose a Lean term, while the existing real Lean checker
  remains the only gate that can assign `FORMAL`.
- Added Lean preflight checks before paid formal generation.
- Added repeated benchmark attempts, observed success@k, per-attempt records, and token/request
  metrics per verification-level bucket.
- Added a raw-formal baseline that bypasses swarm/memory/cascade and compares one direct LLM Lean
  proposal against the same Lean gatekeeper.
- Added a caller-priced cost estimator instead of embedding stale vendor prices.
- Added live opt-in DeepSeek contract testing and mock tests for JSON leakage, schema errors,
  concurrency limits, request budgets, telemetry, formal candidates, and raw baseline execution.

## 0.5.0

- Added stage-level runtime metrics, event/tool/audit counters, and a ten-case deterministic
  end-to-end smoke suite with configurable SLA checks.
- Added explicit pytest taxonomy for unit, integration, e2e, and external Lean tests.
- Added Lean environment probing, static proof-term replay, a vendor-neutral subprocess formal
  prover, and CLI wiring to a real Lean/Mathlib project.
- Added native batch embedding support and single-transaction batch writes for successful and
  negative memories.
- Added configurable buffered audit JSONL persistence with optional `fsync` while preserving the
  logical SHA-256/HMAC chain.
- Added observed concurrency and wall-time metrics to the bounded hypothesis swarm.
- Added `docs/QUICKSTART_RU.md` and an operational validation report that distinguishes already
  solved concerns from remaining ANN/real-prover deployment work.

## 0.4.0

- Added structured negative-knowledge records, deterministic failure generalization, and a
  hybrid SQLite/vector anti-pattern store.
- Added positive and negative prompt priors while keeping both outside verifier evidence.
- Added evidence-derived hypothesis confidence calibration.
- Added EVI/UCB compute allocation with seeded epsilon exploration and hard unit accounting.
- Added counterexample -> bounded sample -> symbolic -> critic -> Lean cascade with early exits.
- Added strict formal gating: symbolic readiness, confidence threshold, clean critic report,
  available budget, and actual Lean acceptance.
- Added compute-cost metrics per verification-level benchmark bucket.
- Added thirteen tests covering negative retrieval, prompt injection, hard budgets, exploration,
  cascade order, formal acceptance/rejection, and cross-run failure reuse.

## 0.3.0

- Added a bounded, role-specialized hypothesis swarm with isolated Pydantic validation and
  deterministic per-agent fallback.
- Added typed `CompetitionRound`/`ArenaStanding` reporting without truth assignment.
- Added persistent SQLite strategy memory with fixed external embeddings, structured
  domain/tool/tag/metadata filters, and exact cosine ranking.
- Added dependency-free math identifier normalization and an optional sentence-transformer
  adapter.
- Added a write gate that rejects sampled-only support while retaining symbolic/formal success
  and gatekeeper-validated counterexample routes.
- Logged swarm, competition, and memory transitions through the existing event/audit path.
- Added seven integration and invariant tests.

## 0.2.0

- Added formal proving adapters, LLM dependency injection, iterative critic/revise, benchmark
  harness, typed tool registry, and tamper-evident audit logging.
