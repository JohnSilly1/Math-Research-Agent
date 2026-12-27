# MRA v0.12.1 — доказательная карта hardening industrial closure

## 1. Исправленная формулировка capability

Доказанное локально утверждение v0.12.1:

> Для conservative source-bound одномерных полиномиальных classification systems с конечным `INTEGER_SET` candidate MRA умеет в штатном pipeline доказать пустоту candidate complement через Gröbner unit ideal, независимо перепроверить closure exact gcd/square-free divisibility и перенести только связанный с текущим source/candidate/IR сертификат в PBAE/ProofDAG.

Не доказанное утверждение:

> MRA в общем случае закрывает completeness bottleneck IMO canary.

Последнее в этом релизе **ложно как описание capability** и больше не используется.

## 2. Production E2E certificate

Process-level E2E без LLM:

```text
Problem:
Find all integers n such that n^2=1 and n^3=n.

Candidate:
{-1, 1}

candidate_symbolic_check:
SYMBOLIC

PBAE:
closed_symbolic
completeness_verified=true
exact_closure=true

Backend:
sympy_groebner_complement
cross_check_agreement=true

LLM API requests:
0

Final verification level:
SYMBOLIC
Final verdict:
supported
```

Артефакт сырой телеметрии: `evidence/v0.12.1/e2e_production_closure.json`.

Ключевое отличие от v0.12.0 test-only demonstration: старый exact-univariate miner не отключается. Два source equality не попадают в его one-equality closure, поэтому это реальная добавочная production-capability industrial backend.

## 3. Differential confirmation

Отдельный randomized probe генерирует системы по конструкции:

```text
common(x) = Π(x-r_i)
p(x) = common(x)*(x-a)
q(x) = common(x)*(x-b)
a != b, a,b not in {r_i}
```

Следовательно common root set известен **до запуска solver** и равен `{r_i}`. Это независимый oracle по построению, а не output того же Gröbner routine.

Зафиксированный probe:

```text
seed=1201
cases=25
passed=25
failed=0
```

Артефакт: `evidence/v0.12.1/randomized_differential_closure.json`.

## 4. Gröbner cross-check

Worker proof route:

```text
f_1=...=f_m=0
candidate complement Π(x-c_i) != 0
→ Rabinowitsch uΠ(x-c_i)-1=0
→ Gröbner basis
→ unit ideal
```

Независимый parent-process verifier:

```text
g = gcd(f_1,...,f_m)
s = squarefree(g)
C(x)=Π(x-c_i)
closure iff C mod s = 0
```

Оба exact пути обязаны согласиться. Искусственно подменённый worker `unit_ideal=true` для incomplete candidate приводит к `ERROR`, а не completeness promotion.

## 5. Promotion binding

`CLOSED` diagnostic принимается PBAE только если одновременно:

```text
status=CLOSED
exact=true
verification_level >= SYMBOLIC
complement_empty=true
source_digest == current immutable source
candidate_binding_digest == current TypedCandidate
ir_digest == freshly rebuilt conservative IR
```

Для Gröbner дополнительно:

```text
cross_check_agreement=true
```

## 6. Verified invariant transfer boundary

Solver IR не принимает invariant только по `verified=true`.

Обязательны:

```text
verification_level >= SYMBOLIC
allowed structured method
matching source_digest
matching variable
safe residual parser
```

Modular SMT invariants имеют ту же source binding. `bool` не принимается как integer modulus/residue несмотря на Python subtype semantics.

## 7. Canary scope probe

Отдельный deterministic canary-3 process probe выполнен с PBAE и industrial backends, 0 API calls.

Результат:

```text
imo-bench-algebra-001:
  level=SAMPLED_TESTS
  PBAE=partial
  industrial_closed=false

imo-bench-algebra-002:
  level=SAMPLED_TESTS
  PBAE=partial
  industrial_closed=false

imo-bench-algebra-003:
  level=SYMBOLIC
  PBAE=partial
  industrial_closed=false
```

Артефакт: `evidence/v0.12.1/canary3_industrial_scope_probe.json`.

Это не failure v0.12.1. Это regression evidence того, что industrial solver не маскируется под reasoning engine для unsupported domains.

## 8. Worker isolation probe

Process-level проверки вне pytest:

```text
hard timeout: TIMEOUT, child killed
oversized equality batch: rejected
bool candidate value: rejected
```

Артефакт: `evidence/v0.12.1/worker_isolation_probe.json`.

## 9. Learning/evaluation isolation

Held-out/development traces теперь имеют две линии защиты:

1. BenchmarkRunner ставит `training_eligible=false` по умолчанию и передаёт provenance в agent/audit state.
2. Learning trace loader карантинирует `training_eligible=false` и известные development problem digests.

Разблокировка evaluation traces требует явного `--allow-evaluation-data`.

Это снижает риск того, что curriculum/policy/value training будет незаметно обучаться на тех же задачах, которыми измеряется closure.

## 10. External generalization

Ни одного результата miniF2F/PutnamBench в build environment нет.

Поэтому допустимая формулировка статуса:

> Finite univariate algebraic industrial closure is locally verified and independently stress-tested. The original IMO completeness bottleneck remains open, and external held-out generalization is not established until an authoritative miniF2F/PutnamBench completeness slice passes the provenance/anti-overlap gate.

## 11. Remaining bottleneck

Следующий reasoning bottleneck остаётся там, где industrial finite algebraic encodings не применимы:

- functional-equation quantifier reasoning;
- floor-sum structural identities/inequalities;
- permutation/global combinatorial lower bounds;
- general branch exhaustiveness over higher-order objects.

Именно этот слой должен усиливаться внутри PBAE/typed IR, а не заменяться новым самописным solver для задач, которые уже умеют Gröbner/SMT.
