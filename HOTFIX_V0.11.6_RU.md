# Math Research Agent v0.11.6 — единая typed trust boundary

## Что было доказано live-прогоном v0.11.5

Функциональное уравнение дало несколько кандидатов с явно записанными семействами функций, но
часть этих кандидатов была сначала помечена как исполняемая, а затем отклонена внутри
`ExperimentRunner` с сообщением `No explicit function family was parsed`. После этого те же
кандидаты оставались в competition, порождали новые словесные ревизии и завершали прогон через
`duplicate_revision`.

Это не отдельный дефект одного регулярного выражения. Конструктивная цепочка была такой:

```text
свободный текст candidate_answer
→ admission объявляет его executable
→ semantic dedup строит свою нормализацию
→ verifier повторно и иначе разбирает тот же текст
→ один слой принимает объект, другой не может его исполнить
→ failed-кандидат остаётся во фронтире
→ оплаченная LLM-ревизия переписывает текст
→ повторные validation failures и duplicate_revision
```

Первопричина: у математического кандидата не было единой типизированной границы доверия. Текст
оставался исполняемым форматом и повторно интерпретировался разными подсистемами.

## Корневое исправление

### 1. Один `TypedCandidate` на весь жизненный цикл

Кандидат разбирается один раз при admission. Только успешно построенный `TypedCandidate` может
получить `candidate_executable=true`. Этот же объект затем используется для:

- semantic identity и swarm deduplication;
- ownership и reuse evidence;
- deterministic adapters;
- obligation-aware ranking;
- critic/frontier logic;
- финального отчёта.

Исходный текст сохраняется как provenance, но downstream-инструменты больше не разбирают его заново.
`source_digest` связывает typed object с исходным ответом. Мутация текста после admission переводит
кандидат в fail-closed `typed_candidate_integrity_error`, а не запускает тихий повторный parsing.

### 2. Типизированные семейства функций

Парсер поддерживает константные, аффинные, полиномиальные и несколько альтернативных семейств,
включая формы вроде:

```text
g(x)=c, c != 0
g(x)=2x+C or g(x)=-2x+C
h(t)=2*t^3+a or h(t)=-2*t^3+a
```

Канонизация:

- нормализует имя аргумента и имена параметров;
- сохраняет ограничения параметров как часть identity;
- не объединяет ограниченное и неограниченное семейство;
- не теряет альтернативы, записанные через `or`, точку с запятой или явный список;
- отклоняет смешанные имена функций и неподдерживаемые ограничения;
- ограничивает длину, число операций, параметры, размер целых и степени;
- запрещает неизвестные вызовы и опасный синтаксис.

### 3. Политика верификации только из исходной задачи

Во время расширенного обследования обнаружилась более глубокая граница доверия: LLM-поля
`assumptions`, `constraints`, `target_claim`, `proof_obligations` и `structured_data.adapter` могли
частично превращаться в управляющую политику.

Теперь:

- task kind сначала определяется по неизменяемому `original_text`;
- смысл side conditions берётся только из исходной формулировки;
- обязательные proof obligations задаёт `ResearchContract`;
- LLM-добавления сохраняются только как proposed metadata;
- synthesis adapter выбирается по исходной задаче или доверенному deterministic synthesizer;
- LLM не может перенаправить кандидат в другой executable adapter.

В частности, фраза «not a linear function» без определения теперь помечается как неоднозначная:
система не придумывает, означает ли `linear` только `ax` или все аффинные `ax+b`.

### 4. Проверка вырождения параметрических семейств

Старая проверка могла посмотреть на общий degree и объявить семейство нелинейным. Это неверно:
`g(x)=p*x^2` содержит линейный/нулевой экземпляр при `p=0`.

Теперь side-condition verifier проверяет существование допустимых значений параметров, при которых
семейство вырождается в:

- аффинную функцию;
- линейную через начало координат.

Ограничение `p != 0` учитывается. Неизвестный или неподдерживаемый случай остаётся непроверенным,
а не получает ложный сертификат.

### 5. Исполняемый фронтир и раннее завершение

- Валидированный контрпример немедленно останавливает дальнейшие проверки данного кандидата.
- `FAILED` и `UNSUPPORTED` не кэшируются как полезное evidence.
- Refuted/deprecated-кандидаты не участвуют в выборе финального ответа, но остаются в аудите.
- Если все кандидаты опровергнуты, фронтир остаётся открытым для нового ответа.
- Если typed candidate валиден, но подходящего verifier adapter нет, прогон завершается как
  `unsupported_claim_family`, а не оплачивает prose revision.
- Частичный synthesis-кандидат остаётся `TESTING`; `SUPPORTED` требует evidence по всем обязательным
  obligations.

### 6. Отдельная политика токенов для swarm

Live-прогоны показали, что `high` reasoning часто съедает весь output budget до финального JSON.
Поднятие общего лимита лечило бы расходами, а не архитектурой.

Добавлен stage-local `LLMRequestPolicy`, который проходит через async/thread boundaries. По умолчанию:

```text
global provider reasoning: как задано пользователем
swarm reasoning: medium
```

Новый CLI-флаг:

```text
--swarm-reasoning-effort low|medium|high|max
```

Политика не может поднять пользовательский token cap и записывает в diagnostics фактически
использованные `request_policy`, `reasoning_effort_used` и `max_tokens_used`.

## Проверка

Offline-проверка сборки:

```text
211 passed
4 external tests skipped
compileall passed
deterministic IMO canary: 2 / 2 / 4, zero API requests
```

Новые regression tests проверяют, среди прочего:

- реальные текстовые формы constant/affine/cubic candidates из live-отчёта;
- alpha-equivalence и constraint-sensitive identity;
- hostile/oversized expressions;
- integrity failure после admission;
- mixed false/constant/affine/cubic competition;
- parameter degeneracy и ограничения;
- source-only task/side-condition/adapter policy;
- невозможность добавить обязательные gates через LLM metadata;
- refuted/all-refuted/unsupported frontier states;
- отсутствие reuse для `FAILED`/`UNSUPPORTED`;
- stage-local swarm policy и восстановление контекста;
- сохранность legacy prove/divisibility routes.

## Честные ограничения

v0.11.6 устраняет разрыв представлений и ряд заранее найденных trust-boundary дефектов, но не
добавляет общего completeness prover. Для трёх canary-задач всё ещё отсутствуют:

- общее доказательство необходимости и полноты floor-sum ответа;
- общий lower bound и универсальный extremizer для перестановок;
- доказательство полноты семейств функционального уравнения.

Реальный DeepSeek и Lean при сборке не вызывались. Stage-local swarm policy проверена fake-client и
concurrency tests; один ограниченный live-probe нужен для измерения фактического token exhaustion.
Ruff отсутствовал в среде сборки.
