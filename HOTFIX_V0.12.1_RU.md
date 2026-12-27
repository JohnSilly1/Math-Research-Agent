# Math Research Agent v0.12.1 — hardening industrial closure и исправление scope

## Что исправлено относительно v0.12.0

v0.12.0 добавила полезный industrial closure слой, но формулировка про «закрытие следующего bottleneck» была слишком широкой. Три development IMO canary, на которых bottleneck completeness был диагностирован, **не закрываются** этим слоем:

- floor-sum classification использует `floor` и конечные суммы;
- permutation minimization требует глобального combinatorial lower bound;
- functional equation требует кванторного reasoning над произвольными функциями/семействами функций.

Текущий `AlgebraicConstraintIRBuilder` намеренно не переводит эти конструкции в конечную полиномиальную систему. Поэтому v0.12.1 трактует Gröbner/SMT как отдельную exact-capability для конечномерных алгебраических классификаций, а не как решение прежнего PBAE bottleneck.

## Реальная production-capability, которой не было видно в v0.12.0

В v0.12.0 unit-тест PBAE отключал старый exact-univariate miner, чтобы принудительно дойти до Gröbner backend. Это доказывало backend изолированно, но не показывало, что он добавляет способность штатному pipeline.

v0.12.1 добавляет общий deterministic candidate path для **конъюнкций одномерных полиномиальных равенств**. Он использует тот же source-bound IR, но discovery остаётся недоказательным. Пример штатного E2E:

```text
Find all integers n such that n^2=1 and n^3=n.
```

Старый `sympy_solveset_exact` miner не закрывает такую формулировку, потому что он принимает одну equality. Новый normal production flow выполняет:

```text
immutable source
→ conservative IR с двумя equalities
→ deterministic candidate discovery {-1, 1}
→ exact symbolic candidate sufficiency
→ PBAE
→ real Groebner complement UNSAT
→ independent gcd/square-free cross-check
→ closed_symbolic
```

Ни один production component для этого прогона не отключается и test-only miner не подставляется.

## Soundness hardening, найденный до финального packaging gate

### 1. Stale verified invariant мог загрязнить solver IR

`verified=true` само по себе не делает invariant переносимым между задачами. Раньше structured residual с разрешённым method мог потенциально попасть в новый solver IR без проверки, что сертификат относится к текущему immutable source.

Теперь дополнительное solver constraint допускается только если одновременно совпадают:

- `source_digest` текущей исходной задачи;
- имя quantified/search variable;
- разрешённый structured certificate method;
- `verified=true`;
- verification level не ниже `SYMBOLIC`.

То же правило применяется к modular constraints для SMT.

### 2. Exact-invariant closure была недостаточно жёсткой

Exact solution invariant теперь не может закрыть completeness, если:

- invariant не verified;
- уровень ниже SYMBOLIC;
- method не входит в allowlist;
- source digest не совпадает;
- domain не помечен exhaustive;
- solution set содержит нестрогие int-значения (`bool` исключён);
- exact solution set отличается от canonical typed candidate.

### 3. Solver promotion теперь связан с IR

Закрывающий backend certificate привязан к трём независимым объектам:

```text
source_digest
candidate_binding_digest
ir_digest
```

Перед promotion PBAE заново строит conservative IR из текущего source+verified invariants и сравнивает digest. Stale/mutated backend diagnostic не может быть повышен до completeness только потому, что у него совпали source и candidate.

### 4. Gröbner получил независимый algebraic cross-check

Proof-producing worker использует Rabinowitsch + Gröbner unit ideal. В родительском процессе результат независимо перепроверяется другим точным алгоритмом для текущего univariate scope:

```text
common roots equalities = roots(gcd(polynomials))
all common roots lie in candidate
⇔ squarefree(gcd) divides Π(x-c)
```

Если worker и gcd/square-free checker расходятся, результат становится `ERROR`, а не `CLOSED`.

Это не второй custom inference engine: checker не ищет proof strategy, а независимо проверяет конкретный absence claim другим exact algebraic маршрутом.

### 5. Worker resource boundaries

Standalone Gröbner worker теперь ограничивает:

- размер stdin;
- количество equalities;
- длину coefficient vectors;
- размер rational literals;
- число candidate values;
- число цифр candidate integers;
- размер basis preview.

Hard timeout реализован через отдельный subprocess + kill на `TimeoutExpired`, поэтому pathological solver workload не остаётся работать в фоне.

### 6. Explicit wheel package discovery

Packaging gate обнаружил конфликт нового top-level `evidence/` с автоматическим namespace-package discovery setuptools: wheel build отказался продолжать из-за двух top-level packages. Это не скрыто переносом файлов. В `pyproject.toml` теперь явно зафиксировано, что Python distribution включает только `math_research_agent*`; `tests/`, `benchmarks/` и `evidence/` остаются source-артефактами и не могут случайно попасть в wheel как packages.

### 6. Candidate sufficiency и completeness не смешиваются

Даже если candidate — strict superset настоящего solution set, complement действительно может быть пуст. Это **не означает**, что candidate является точным ответом. Поэтому production path требует сначала positive candidate evidence; spurious listed member даёт validated counterexample и блокирует PBAE eligibility. Completeness-only certificate не может «отмыть» неправильный candidate.

## Evaluation leakage / held-out hardening

Три IMO canary больше не являются неявственным «единственным внешним ориентиром».

### Built-in development registry

Уникальные задачи из текущего IMO pilot/canary набора упакованы в `math_research_agent.benchmark.development_registry`. Held-out validator всегда проверяет exact/near overlap с ними, даже если caller забыл передать `--known-manifest` и даже если top-level benchmark JSONL отсутствуют в wheel.

### Authoritative index обязателен для trust-ready режима

Self-declared поля

```text
source=miniF2F
upstream_id=...
source_problem_sha256=...
```

больше не достаточны для external trust. По умолчанию slice становится `trust_ready=true` только когда `(source, upstream_id, split, problem hash)` совпадают с отдельно переданным authoritative source index. Duplicate authority keys и duplicate upstream ids fail closed.

`--manifest-only` остаётся для проверки schema/anti-overlap, но такой запуск не должен использоваться как доказательство внешней generalization.

### Benchmark traces quarantined from learning

Benchmark execution теперь считается evaluation по умолчанию:

```text
training_eligible = false
```

если manifest явно не opt-in'ит training. Эта provenance передаётся в `TaskState` и proof-search audit transitions.

`math-research-train-search` по умолчанию пропускает:

- transitions с `training_eligible=false`;
- transitions известных development-problem digest.

Нужен явный `--allow-evaluation-data`, чтобы снять quarantine. Это защищает от случайного обучения на canary/held-out следах.

## Что v0.12.1 НЕ закрывает

Никакой новой формулировкой нельзя считать закрытыми:

```text
IMO floor-sum completeness
IMO permutation global lower bound
IMO functional-equation family completeness
arbitrary quantified functional reasoning
higher-order logic
transcendental classification
multivariable typed candidate families
```

На deterministic canary-3 industrial probe все три задачи дали `industrial_closed=false`.

Это ожидаемый и теперь явно зафиксированный regression invariant.

## External benchmark status

В build environment нет authoritative miniF2F/PutnamBench corpus и web access. Поэтому v0.12.1 **не заявляет** результат на внешнем held-out slice.

Сейчас есть только gate, quarantine и provenance machinery. Внешняя generalization появится только после реального upstream slice, который не использовался при ручной отладке и проходит authoritative/anti-overlap validation.

## Runtime Z3 status

`z3-solver` остаётся optional dependency. В build environment он отсутствует. Проверен fail-closed `UNAVAILABLE` path, но runtime `Z3 UNSAT` нельзя считать подтверждённым этим build.

## Что является независимым подтверждением релиза

Помимо pytest выполняются отдельные process-level проверки:

1. normal production E2E с реальным `closed_symbolic` через Gröbner;
2. randomized differential algebra probe с oracle, заданным конструкцией root set;
3. metamorphic permutation/reordering source equalities;
4. direct worker hard-timeout и malformed/oversized input probes;
5. deterministic 3-canary scope probe, подтверждающий отсутствие ложного industrial closure;
6. compileall;
7. wheel installation в отдельный target и E2E уже из установленного wheel;
8. source ZIP extraction и повторный regression gate.

Итоговые числа фиксируются в `BUILD_INFO.txt` после упаковки.
