# Доказательная карта Math Research Agent v0.11.9

## Тезис

Первопричиной лишнего PBAE-run и логически несовместимых активных ответов было отсутствие общего
слоя entailment между конкурирующими `TypedCandidate`, а не отдельный дефект ranking, PBAE или
reporting.

## Наблюдаемая цепочка до исправления

```text
H1: solution set = empty
H2: explicit non-empty family
H2 symbolic verification -> exact solution witness
H1 remains active
PBAE(H1) runs
PBAE(H2) runs
```

Evidence H2 не меняло жизненный цикл H1, хотя конкретная проверенная функция является строгим
контрпримером утверждению H1.

## Новый инвариант системы

```text
validated existential witness w of candidate B
AND exact proof that w is outside candidate A
=> A.status = REFUTED
=> zero-cost derived counterexample is recorded
=> A is ineligible for tools, PBAE, ranking, final answer, and confidence promotion
```

Ни sampled survival, ни LLM-текст, ни различие canonical strings не удовлетворяют этому инварианту.

## Границы доверия

### Источник свидетеля

Свидетель принимается только из успешного experiment с достаточным уровнем. Перед переносом
проверяется его принадлежность source candidate. Так evidence, ошибочно прикреплённое к `{3}`, не
может перенести `7` как решение.

### Проверка containment

Решение `outside` допускается только при точном сертификате:

- integer membership;
- пустое function-family set;
- точное symbolic equality для параметр-свободного семейства;
- решаемая линейная система параметров с проверкой constraints;
- exact formula assignment/value.

Нелинейная или недоопределённая параметрическая принадлежность возвращает `unknown`.

### Целостность TypedCandidate

`source_digest` связывал исходные поля, но не защищал сохранённый производный payload от внутренней
мутации. v0.11.9 хранит `typed_candidate_integrity_digest`. Для старого состояния без digest объект
реконструируется из source fields и сравнивается по всем семантическим/исполняемым полям.

## Порядок выполнения

Propagation вызывается:

1. после каждого дешёвого/символического experiment;
2. перед PBAE;
3. после formal stage.

Allocator учитывает только доказуемый strict structural superset как приоритет источника будущего
свидетеля. Exploration не может обойти незакрытую lifecycle dependency. Это экономия выполнения,
но не математическое evidence.

## Учёт затрат

```text
evidence_records
= executed experiments
+ cache reuse records
+ zero-cost derived evidence
```

Отдельно публикуются:

- `experiments_run` и `tool_calls` — только реальные исполнения;
- `derived_evidence_results`;
- `cross_candidate_refutations`;
- PBAE provider invocations/requests/success/failure/token exhaustion.

## Конструктивные тестовые классы

Проверяются:

- `{3}` против `{3,7}`;
- два взаимно неполных disjoint integer candidates без order bias;
- эквивалентные candidates без ложного refutation;
- sampled witness без переноса;
- empty functional candidate против символически проверенного cubic witness;
- parameterized family membership/non-membership;
- parameter-free exact symbolic non-membership;
- formula point witness против неверной универсальной формулы;
- forged source witness;
- malicious expression payload;
- mutated typed payload;
- preflight, failed, token-exhausted и two-request fallback PBAE accounting;
- полный пяти-вызовный fake-LLM workflow с одним PBAE-run только для жизнеспособного кандидата.

## Что этот релиз не утверждает

- Он не доказывает три IMO-canary задачи.
- Он не превращает self-debate в completeness proof.
- Он не считает все множества функциональных семейств разрешимыми на включение.
- Он не повышает confidence без verifier evidence.
