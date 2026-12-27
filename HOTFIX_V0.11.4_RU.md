# Math Research Agent v0.11.4: проверяемые каналы ответа, профиль уверенности и контрактный routing

## Метод расследования

Три предложенные причины не принимались на веру. Для каждой была восстановлена полная цепочка
`наблюдение -> кодовый путь -> минимальный воспроизводитель -> регрессионный тест -> исправление`.
Исправления не меняют рабочие маршруты `prove`, divisibility, equation solver и Lean.

## 1. Пустые ответы DeepSeek swarm

### Что доказано

В live-отчётах SHA-256 ответа равен `e3b0c442...`, то есть digest пустой строки. В провайдере
`_extract_message()` уже извлекал и `message.content`, и `reasoning_content`, но
`_complete_json_sync()` передавал в JSON parser только `content`. Минимальный mock-response с
пустым `content` и валидным JSON внутри `reasoning_content` воспроизводил исходный отказ.

### Что не было доказано старыми логами

Старые отчёты не сохраняли `finish_reason`, число символов в обоих каналах и источник финального
ответа. Поэтому из одного пустого digest нельзя доказать, что готовый ответ обязательно находился в
`reasoning_content`. Возможен второй сценарий: reasoning исчерпал `max_tokens`, а финальный ответ
вообще не был создан.

### Исправление

Для structured JSON вызовов:

1. сначала разбирается обычный `content`;
2. если он пуст, `reasoning_content` сканируется однопроходным balanced-JSON extractor;
3. объект принимается только после полной Pydantic-валидации по запрошенной схеме;
4. raw reasoning и `str(message)` никогда не становятся ответом вслепую;
5. call record хранит `answer_source`, `content_chars`, `reasoning_chars`, `empty_content`,
   `finish_reason` и `token_exhausted`.

Невалидный reasoning по-прежнему отклоняется. Если `finish_reason=length`, ошибка теперь прямо
показывает token exhaustion, а не маскирует его как обычный JSON contract failure.

## 2. Confidence 0.00 при SYMBOLIC

### Доказанная первопричина

Предположение про произведение обязательств не подтвердилось. В report writer была прямая ветка:

```python
if verdict == ClaimVerdict.UNRESOLVED:
    return 0.0
```

Она стирала любое частичное машинно проверенное знание. Поэтому символически доказанная
корректность двух семейств функций превращалась в `0.00` только из-за незакрытой полноты.

### Исправление

`FinalReport` теперь содержит:

- `candidate_validity_confidence`;
- `answer_completeness_confidence`;
- `obligation_confidence` по каждому proof obligation;
- совместимое поле `confidence`, которое для unresolved synthesis отражает проверенную валидность
  кандидата, а не заявляет полноту ответа.

Для функционального уравнения ожидаемый профиль:

```text
candidate_satisfaction: 0.75
side_conditions:        0.75
candidate_completeness: 0.00
candidate validity:     0.75
answer completeness:    0.00
verdict:                 unresolved
```

Такой отчёт не обнуляет доказанную часть и не превращает её в полное решение.

## 3. Generic tools на структурных synthesis-задачах

### Доказанная первопричина

LLM-поле `tests_to_run` считалось авторитетным. `ExperimentRunner` проверял только существование
имени инструмента, а EVI/UCB allocator планировал любой зарегистрированный request. Ни один слой не
проверял совместимость input schema инструмента с `ResearchContract`.

Поэтому естественно-язычный functional-equation candidate отправлялся в `sympy_factor`, а
optimization candidate — в divisibility tester. Эти инструменты ожидают `ParsedClaim`, тогда как
synthesis pipeline уже имеет `structured_candidate` и proof obligations.

### Исправление

Добавлен единый `ToolRoutingPolicy` в `research/tool_routing.py`. Он применяется в трёх местах:

1. при создании гипотезы;
2. при EVI/UCB compute allocation;
3. непосредственно перед исполнением.

Для top-level synthesis контрактов разрешены только реально реализованные совместимые маршруты:

```text
candidate_falsification
candidate_symbolic_check
```

Generic tools сохраняются для `prove` и typed equation/inequality/divisibility маршрутов. Даже если
кто-то изменит `hypothesis.tests_to_run` после генерации, allocator и runner повторно применят тот же
контракт. Отклонённые requests записываются в metadata как `rejected_incompatible`.

## Почему предложенный `str(message)` не использован

`str(message)` не является стабильным API-контрактом, может содержать repr служебных полей,
reasoning prose и невалидный JSON. Его слепое использование переносит ошибку из provider layer в
agent logic. В v0.11.4 fallback допускается только после schema validation конкретного JSON object.

## Проверка

- полный offline pytest: `182 passed, 4 skipped`;
- `compileall`: passed;
- regression: empty content + valid reasoning JSON -> recovered and schema validated;
- regression: empty content + non-JSON reasoning + `finish_reason=length` -> rejected with
  `token_exhausted=true`;
- regression: symbolic functional candidate -> validity `0.75`, completeness `0.00`, verdict
  `unresolved`;
- regression: LLM просит factorization/algebra/inequality для functional equation -> plan заменён
  на candidate tools;
- defense in depth: ручная мутация tool list после generation не обходит allocator и runner;
- deterministic IMO canary сохраняет прежние уровни и кандидаты.

Live DeepSeek и Lean в offline-среде сборки не вызывались. Следующий live canary должен показать,
какой из двух сценариев пустого ответа происходил реально: schema-valid answer in reasoning либо
`token_exhausted=true` без финального объекта.
