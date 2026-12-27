# Доказательная карта первопричины v0.11.7

## Наблюдение из live-probe v0.11.6

Одновременно наблюдались:

```text
finish_reason=stop
contract_validated=true
reasoning_effort_used=medium
token_exhausted=false
```

и затем:

```text
typed_candidate_parse_failed:no_explicit_function_family
```

для двух swarm-ролей. Итог запуска:

```text
LLM API requests: 7
LLM total tokens: 34 666
Stop reason: evidence_frontier_saturated
```

Провайдер и внешний JSON-контракт работали. Ошибка возникала между schema validation и typed
admission.

## Конкурирующие гипотезы

### H1: виноват token exhaustion

Опровергнуто наблюдением `finish_reason=stop`, `token_exhausted=false` для отвергнутых результатов.

### H2: провайдер потерял `reasoning_content`

Опровергнуто: `answer_source=content`, ненулевой `content_chars`, внешний контракт прошёл.

### H3: нужен ещё один regex функциональных формул

Недостаточно. Regex мог бы принять конкретную форму текущего ответа, но не обеспечивал бы
совпадение schema, identity и executor для следующей нотации. Он лечил бы один симптом.

### H4: production schema не типизировала математический кандидат

Подтверждено архитектурой и тестом:

```text
внешний JSON валиден
candidate_answer свободный
повторный parse не находит family
```

После замены на discriminated structured candidate fake end-to-end workflow использует ровно пять
вызовов и не выполняет repair/revision.

## Причинная цепочка

```text
слишком слабая LLM schema
-> свободный текст внутри schema-valid объекта
-> повторная интерпретация после границы провайдера
-> несовпадение admission и генерации
-> fallback/repair
-> дополнительные API-вызовы
-> потеря части candidate diversity
```

## Конструктивное подтверждение исправления

### Schema compatibility

Тест проверяет, что production functional prompt содержит только `function_family_set` и не
содержит `candidate_answer`, `integer_set` или `structured_classification`.

### Direct materialization

Две cubic family specs материализуются напрямую в один `TypedCandidate`; legacy text parser не
вызывается.

### Cross-kind rejection

Function family payload с integer fields, boolean integer values, undeclared/unused parameters,
contradictory constraints и unsafe expressions отклоняются до hypothesis competition.

### API budget

Fake full-agent test:

```text
schemas:
  ProblemAnalysisProposal                  x1
  StrategyProposalBatch                    x1
  FunctionFamilyHypothesisProposalBatch    x3
provider calls: 5
LLM API requests in report: 5
tool calls: 2
stop reason: evidence_frontier_saturated
```

Invalid-role test:

```text
3 swarm roles
3 provider calls
0 per-role repairs
deterministic fallback retained
```

## Упреждающие находки и доказательства

### Fixed-parameter identity

Тест доказывает равенство semantic identity:

```text
2*x^3+c*x^2, c=0
2*x^3
```

То же проверено для singleton bounds `c>=0, c<=0`.

### Exact sampling

Тесты строят допустимые точки для `c>100` и рациональных ограничений; перебор 181 допустимой
комбинации простых constraints не обнаружил ни одного admitted family без sample assignment.

### Exact residual

Для `g(x)=c*x^2, c=1/2` найден точный witness с residual `-45/2`; никакого преобразования к `int`
не происходит.

### Constraint-sensitive symbolic safety

Для

```text
g(x)=2*x^3+floor(c)*x^2, 0<c<1
```

bounded exact sampling проходит, а символический слой возвращает `UNSUPPORTED`, не ложный
counterexample.

### Joint side-condition satisfiability

Для coefficient equation `a+b=0` совместно с `a>0`, `b>0` degeneracy признана невозможной. Без
ограничений та же семья корректно помечается как способная выродиться в affine member.

### Semantic conventions

Два benchmark cases имеют разные problem identities и разные deterministic candidates:

```text
affine:         ±2*x^3+c
through-origin: c!=0 plus ±2*x^3+c
```

## Граница утверждений

Тесты подтверждают корректность candidate protocol, routing, exact bounded checks и честное
сохранение незакрытых obligations. Они не являются доказательством `candidate_completeness` и не
заменяют Lean proof.
