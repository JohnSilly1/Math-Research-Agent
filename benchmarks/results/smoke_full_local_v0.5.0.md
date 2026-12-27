# Math Research Agent Smoke Suite

- Profile: full-local-no-llm
- Python: 3.13.5
- Platform: Linux-6.12.13-x86_64-with-glibc2.41
- Cases: 10
- Expectation passes: 10/10
- SLA passes: 10/10
- Median elapsed: 22.110 ms
- p95 elapsed: 72.868 ms
- Max elapsed: 84.169 ms
- Total LLM calls: 0
- Total tool calls: 52
- Total compute units: 606

| Case | Verdict | Level | Median ms | Tools | Units | Expectations | SLA |
|---|---:|---:|---:|---:|---:|---:|---:|
| divisibility-cubic-6 | supported | SYMBOLIC | 30.712 | 8 | 79 | PASS | PASS |
| divisibility-fifth-30 | supported | SYMBOLIC | 28.693 | 8 | 79 | PASS | PASS |
| false-euler-prime | refuted | SAMPLED_TESTS | 25.453 | 4 | 6 | PASS | PASS |
| false-odd-prime | refuted | SAMPLED_TESTS | 13.674 | 4 | 6 | PASS | PASS |
| quadratic-equation | supported | SYMBOLIC | 18.079 | 4 | 82 | PASS | PASS |
| square-nonnegative | supported | SYMBOLIC | 11.993 | 4 | 82 | PASS | PASS |
| difference-square | supported | SYMBOLIC | 18.754 | 4 | 82 | PASS | PASS |
| even-product | supported | SYMBOLIC | 28.033 | 8 | 79 | PASS | PASS |
| false-divisibility-4 | refuted | SAMPLED_TESTS | 20.030 | 4 | 29 | PASS | PASS |
| complex-roots | supported | SYMBOLIC | 17.358 | 4 | 82 | PASS | PASS |
