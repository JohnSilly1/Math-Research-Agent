# External benchmark manifests

The repository does not vendor miniF2F or Formal Conjectures. Clone the upstream dataset,
create a JSONL subset using `BenchmarkCase`, and run:

```bash
python scripts/run_benchmark.py /path/to/subset.jsonl \
  --json benchmark-report.json \
  --markdown benchmark-report.md
```

For miniF2F, `load_mini_f2f_manifest(manifest, lean_root=clone_root)` validates every optional
`lean_file` reference. Reports contain pass rates per expected verification level and never a
single aggregate accuracy.

When `verification_cascade_enabled` is active, each case also reports `compute_units_spent` and
whether a formal attempt was made. Level buckets include total and mean compute units so EVI,
UCB, confidence, and formal-gate thresholds can be calibrated on a validation split without
introducing an aggregate accuracy metric.

## Operational smoke suite

```bash
math-research-smoke --profile default --repeat 5 --sla-ms 1000
math-research-smoke --profile full-local --repeat 3 --sla-ms 1000
```

The built-in ten-case suite records wall time, stage timings, LLM calls, tool calls, event count,
compute units, verdict, confidence, and verification level. It is a regression/SLA harness, not a
claim of miniF2F performance.

Retained build results are under `benchmarks/results/`.

## Memory microbenchmark

```bash
python scripts/benchmark_memory.py --count 10000 --batch-size 500 \
  --candidate-limit 500 --query-repeats 20 --json memory_10k.json
```

This measures fixed-embedding batch insertion and candidate-limited exact cosine retrieval. It
must not be interpreted as an ANN benchmark or evidence that recall remains adequate at 100K+.


## DeepSeek-compatible agent and raw baseline

Install `.[deepseek]`, set `DEEPSEEK_API_KEY` and an exact current `DEEPSEEK_MODEL`, then run:

```bash
math-research-benchmark subset.jsonl --mode agent --attempts 5 \
  --llm-provider deepseek --deepseek-model "$DEEPSEEK_MODEL" \
  --json agent.json --markdown agent.md
```

For direct proof-term comparison with real Lean:

```bash
math-research-benchmark formal_subset.jsonl --mode raw-formal --attempts 1 \
  --llm-provider deepseek --deepseek-model "$DEEPSEEK_MODEL" \
  --lean-command "lake env lean" --lean-project-dir /path/to/mathlib \
  --json raw.json --markdown raw.md
```

The report records every attempt, observed success@k, API requests, and prompt/completion/
reasoning/cache tokens. It does not contain a hard-coded vendor price. Use `math-research-cost`
with current prices from the endpoint.
