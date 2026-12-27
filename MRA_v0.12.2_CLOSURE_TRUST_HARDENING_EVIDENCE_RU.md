# MRA v0.12.2 — доказательная карта closure trust hardening

## 1. Что доказано этим релизом

Доказанное локально утверждение ограничено:

> Для поддерживаемого finite univariate polynomial classification path v0.12.2 не использует неполный conservative IR как доказательство candidate sufficiency, сохраняет source-owned sign qualifiers, связывает solver evidence с authoritative problem context и не позволяет raw experiment metadata повышать proof obligations в обход общей trust boundary.

Это **не** утверждение, что общий completeness bottleneck проекта закрыт.

## 2. Независимый differential root-cause probe

Проблема:

```text
Find all positive integers n such that n^2=1 and n^3=n.
```

Результат исходного v0.12.1 архива:

```text
candidate: [-1, 1]
pbae_closed: true
verification_level: SYMBOLIC
api_requests: 0
```

Результат v0.12.2:

```text
candidate: [1]
pbae_closed: false   # SMT отключён; ложного closure нет
verification_level: SYMBOLIC по найденному candidate evidence
api_requests: 0
```

Артефакты:

- `evidence/v0.12.2/baseline_v0121_positive_domain_probe.json`
- `evidence/v0.12.2/hardened_v0122_positive_domain_probe.json`

Это проверка против **предыдущей реализации**, а не тест, написанный только вокруг нового кода.

## 3. Source-coverage/metamorphic probe

Выполнено 40 seeded randomized задач с двумя общими полиномиальными корнями и случайным domain qualifier из:

```text
all integers
positive integers
negative integers
nonnegative integers
nonpositive integers
```

Для каждого случая deterministic candidate сравнивался с независимо вычисленным фильтром корней. 40/40 совпали.

Дополнительно две задачи с trailing source constraints подтвердили:

```text
source_constraint_complete = false
candidate proposals from generic polynomial synthesizer = 0
```

Артефакт: `evidence/v0.12.2/domain_and_source_coverage_metamorphic.json`.

## 4. Regression/fault injection

Добавлены проверки следующих failure modes:

- positive-domain loss;
- trailing source condition ignored by sufficiency;
- ERROR result attempts to forge SYMBOLIC obligation;
- SAMPLED result attempts to forge FORMAL obligation;
- nested integer witness attempts to exceed parent authority;
- PBAE start without trusted candidate evidence;
- stale solver certificate after authoritative semantic mutation;
- computed exponent before SymPy expansion;
- stale problem identity at symbolic reconstruct boundary;
- authoritative semantic convention persistence.

Полный regression после исправления compatibility issue local-vs-aggregate witness scope:

```text
350 passed, 4 skipped
```

## 5. Original IMO canaries не маскируются industrial closure

Zero-API deterministic probe снова проверил все три development canary.

Результат:

```text
imo-bench-algebra-001: industrial CLOSED = false
imo-bench-algebra-002: industrial CLOSED = false
imo-bench-algebra-003: industrial CLOSED = false
```

Причины остаются ожидаемыми: floor-sum, optimize_min/permutation и functional-equation task kind не являются finite polynomial classification IR.

Артефакт: `evidence/v0.12.2/canary3_no_false_industrial_closure.json`.

## 6. Package-level independent check

Wheel построен из project metadata и установлен в отдельный target directory. E2E запуск выполнялся вне source tree через установленный пакет.

Проверено:

```text
version = 0.12.2
canonical conjunction -> candidate [-1,1], exact PBAE closure true
positive-domain conjunction -> candidate [1], false PBAE closure отсутствует
API requests = 0
```

Этот gate одновременно проверяет, что `_groebner_worker.py` реально попал в wheel и может быть найден из installed package.

Артефакт: `evidence/v0.12.2/wheel_installed_e2e.json`.

## 7. Static/runtime compatibility

```text
compileall: PASS
pkgutil/importlib walk: 133 modules imported, 0 failures
z3 available: false
ruff available: false
```

`pip check` общей среды возвращает уже существующий внешний конфликт:

```text
moviepy 2.2.1 requires pillow<12.0,>=9.2.0
installed Pillow = 12.3.0
```

Math Research Agent не зависит от moviepy или Pillow, поэтому этот результат не используется как project dependency failure.

## 8. Что ещё не доказано

Не заявляется:

- реальный Z3 runtime в текущей build environment;
- внешний held-out miniF2F/PutnamBench generalization result;
- completeness исходных floor-sum/permutation/functional-equation canary;
- формальная Lean-проверка industrial closure certificate.

External held-out gate должен использовать authoritative corpus/provenance и development-overlap quarantine. До появления такого corpus результаты на трёх development canary нельзя трактовать как generalization evidence.

## 9. Итоговая граница доверия

После v0.12.2 цепочка выглядит так:

```text
source + authoritative semantics
→ source-bound ProblemSpec
→ conservative necessary IR
→ [optional strict full-source coverage certificate]
→ candidate discovery (не evidence)
→ typed admission
→ independently repeated candidate verification
→ trusted obligation evidence boundary
→ PBAE only after candidate evidence
→ Groebner/SMT complement closure
→ source/problem/candidate/IR binding check
→ exact completeness promotion
```

Ключевой принцип: **UNSAT может использовать ослабленные необходимые условия; positive sufficiency — нет.**
