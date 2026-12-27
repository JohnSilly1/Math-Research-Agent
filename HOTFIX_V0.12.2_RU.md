# Math Research Agent v0.12.2 — closure trust-boundary hardening

## Что исправлено на самом деле

v0.12.2 не заявляет, что industrial closure решил прежний IMO bottleneck. Его задача — закрыть обнаруженную soundness-дыру между source parsing, candidate discovery, symbolic sufficiency и exact complement closure.

Детерминированное сравнение v0.12.1 и v0.12.2 воспроизводит первопричину на задаче:

```text
Find all positive integers n such that n^2=1 and n^3=n.
```

v0.12.1 теряла слово `positive`, строила кандидат `{-1,1}`, символически подтверждала его как будто source IR был полным и затем закрывала complement. v0.12.2 сохраняет доменный квалификатор, получает `{1}` и при отключённом SMT честно оставляет completeness открытой. Оба запуска выполняются без LLM/API.

## Корневая причина

В v0.12.1 один объект `AlgebraicConstraintIR` использовался сразу в двух несовместимых логических ролях:

1. как **консервативный набор необходимых условий** для доказательства отсутствия решений вне кандидата;
2. как **полное представление исходного условия** для доказательства, что каждый член кандидата действительно является решением.

Для UNSAT первая роль корректна: ослабление условий увеличивает множество возможных контрпримеров, поэтому UNSAT ослабленной системы всё ещё является доказательством отсутствия контрпримеров исходной задачи. Для candidate sufficiency это логически неверно: решение ослабленной системы может нарушать пропущенное исходное условие.

Теперь IR содержит отдельные поля:

```text
source_constraint_complete
source_coverage_reason
problem_binding_digest
```

Candidate synthesis и positive symbolic verification требуют `source_constraint_complete=true`. Industrial absence closure может пользоваться неполным necessary-condition IR, но только для proof-by-absence.

## Домен больше не теряет семантику

Добавлен `NumericDomainSpec`. Различаются:

```text
integer
positive integer
negative integer
nonnegative integer
nonpositive integer
```

и аналогичные real-domain формы. Квалификатор превращается в явное polynomial-order ограничение. Gröbner не пытается интерпретировать inequalities и fail-closed передаёт их SMT. При отключённом/недоступном SMT completeness не повышается.

## Полное покрытие source

Положительное доказательство кандидата разрешено только для узкой канонической grammar, когда **весь хвост исходного условия** был переведён. Например:

```text
Find all integers n such that n^2=1 and n^3=n.
```

может получить `source_constraint_complete=true`.

Но:

```text
Find all integers n such that n^2=1 and n^3=n. Also require n>0.
```

не считается полностью переведённым. Система не пытается угадать значение второй фразы и не выдаёт positive symbolic sufficiency на основании первой части.

## Problem binding

Raw source hash недостаточен, если caller добавил authoritative semantics. Exact closure теперь привязывается к:

```text
original source
problem task kind
semantic conventions
deterministic research contract
candidate payload
algebraic IR
```

Через `problem_binding_digest`, `candidate_binding_digest` и `ir_digest` stale certificate не может быть повторно повышен после изменения authoritative context.

Hypothesis admission дополнительно сохраняет:

```text
semantic_conventions
problem_identity
research_contract
```

При reconstruct-on-tool boundary symbolic checker сверяет их и fail-closed при drift.

## Evidence trust boundary

До v0.12.2 `Verifier` мог прочитать `obligation_levels` из raw tool output отдельно от статуса результата. Теоретически ERROR, counterexample или buggy adapter мог записать высокий уровень и повлиять на claim coverage/level.

Теперь существует единая функция:

```text
trusted_experiment_obligation_levels
```

Она принимает obligation evidence только если:

- experiment status положительный;
- `claim_support` не false;
- validated counterexample отсутствует;
- obligation явно присутствует в `verified_obligations`;
- raw level является валидным enum;
- level не превышает authority всего experiment;
- FORMAL допускается только при `FORMAL_ACCEPTED`.

Verifier, PBAE и cross-candidate legacy extraction используют этот общий trust boundary.

## Local witness scope ≠ aggregate experiment scope

Отдельно исправлен конфликт, обнаруженный уже полным regression после первой версии hardening.

Optimization experiment может быть `SAMPLED_TESTS` по бесконечному параметру `a`, но конкретная точка `a=8` внутри него может быть вычислена exhaustive по конечному пространству перестановок и иметь `BOUNDED_EXHAUSTIVE` как **локальный witness**.

Поэтому blanket rule `witness_level <= experiment_level` оказался слишком грубым. Теперь повышение локального `formula_value` до `BOUNDED_EXHAUSTIVE` разрешается только при наличии:

```text
obligation_scope = bounded_parameter_range_with_exhaustive_inner_domain
exact_assignment_results с совпадающей assignment/value
solution_witnesses_validated = true
```

FORMAL таким путём получить нельзя. Для integer/function witness произвольное nested escalation по-прежнему отклоняется.

## PBAE eligibility

PBAE больше не должен быть первым компонентом, который придаёт кандидату положительную достоверность. Если у задачи есть non-completeness obligation (например `candidate_sufficiency`), PBAE запускается только после появления trusted evidence хотя бы по одному такому obligation.

## SymPy/resource hardening

До SymPy construction добавлены лимиты:

```text
AST nodes <= 256
AST depth <= 64
exponent обязан быть literal integer
polynomial degree limit
term limit
integer/coefficient digit limits
```

Integer-root discovery в deterministic candidate synthesis переведён с general `solveset` на `ground_roots` для rational univariate polynomials.

## Что намеренно не расширено

v0.12.2 всё ещё не переводит в industrial polynomial IR:

- `floor` / floor sums;
- permutations/bijections;
- optimization quantifiers;
- arbitrary functions;
- functional-equation family completeness;
- общие higher-order quantifiers.

Это значит, что v0.12.2 — soundness/hardening release industrial closure, а не заявление о решении исходных трёх IMO completeness obligations.

## Проверки

Все проверки релиза — локальные и deterministic. Внешний LLM/API не использовался.

Основные gate:

```text
focused closure/trust tests: PASS
full pytest: 350 passed, 4 skipped
compileall: PASS
all package modules import: 133 / 133
v0.12.1 -> v0.12.2 differential root-cause probe: PASS
40 randomized domain/source-coverage metamorphic cases: PASS
3 IMO canary industrial-scope probes: PASS, no false industrial CLOSED
wheel build: PASS
installed-wheel canonical E2E: CLOSED
installed-wheel positive-domain E2E: no false CLOSED
API requests in all new deterministic probes: 0
```

`z3-solver` отсутствует в build environment, поэтому реальный SMT runtime path не заявляется как протестированный здесь. Код сохраняет explicit `UNAVAILABLE` вместо эмуляции. `ruff` также отсутствует. Глобальный `pip check` видит посторонний конфликт `moviepy/Pillow` в общей среде; он не относится к зависимостям Math Research Agent.
