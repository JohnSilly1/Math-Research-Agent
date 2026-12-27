# External held-out completeness slice

This directory intentionally contains **no hand-copied evaluation problems**.

The industrial-closure work provides a gate for a held-out slice drawn from **miniF2F** or
**PutnamBench**. The upstream benchmark text must be obtained from an authoritative local checkout
or export and converted to the common JSONL `BenchmarkCase` format. Every row must include:

- `source`: exactly `miniF2F` or `PutnamBench`;
- `split`: `test`, `validation`, `heldout`, or `holdout`;
- a tag such as `completeness`, `find_all`, or `classify`;
- `metadata.training_eligible: false`;
- `metadata.upstream_id`: the upstream benchmark identifier;
- `metadata.source_problem_sha256`: SHA-256 of the normalized problem text.

A separate **authoritative source index** must contain the same `(source, upstream_id, split,
source_problem_sha256)` records. A slice does not become `trust_ready` merely because its own rows
self-declare miniF2F/PutnamBench provenance.

Validate before evaluation:

```powershell
math-research-validate-completeness-slice `
  ".\benchmarks\external_completeness\slice.jsonl" `
  --authoritative-index ".\benchmarks\external_completeness\authoritative_index.jsonl" `
  --minimum-cases 10
```

The validator always checks against the development IMO registry packaged inside the library, so
forgetting `--known-manifest` cannot silently disable the primary anti-leakage guard. Additional
local/training manifests may still be supplied:

```powershell
math-research-validate-completeness-slice `
  ".\benchmarks\external_completeness\slice.jsonl" `
  --authoritative-index ".\benchmarks\external_completeness\authoritative_index.jsonl" `
  --known-manifest ".\benchmarks\some_other_training_set.jsonl" `
  --minimum-cases 10
```

`--manifest-only` validates schema, non-training metadata and anti-overlap, but intentionally does
**not** establish external provenance and must not be reported as a generalization result.

Benchmark execution is treated as evaluation by default. Agent/audit provenance carries
`training_eligible=false` unless a benchmark case explicitly opts into training, and
`math-research-train-search` quarantines non-training/development traces unless the operator gives
the explicit `--allow-evaluation-data` override.

No claim of miniF2F/PutnamBench generalization should be made until a real upstream slice passes
this gate and is run. The source corpus was not available in the v0.12.1 build environment, so the
release ships the trust boundary rather than fabricated benchmark rows.
