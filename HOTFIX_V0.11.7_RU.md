# Math Research Agent v0.11.7 — structured candidate protocol

## Зачем понадобилась эта версия

Live-probe v0.11.6 доказал противоречие на границе генерации кандидата:

- DeepSeek завершал вызов штатно (`finish_reason=stop`);
- внешний Pydantic JSON-контракт проходил;
- `reasoning_effort_used=medium`, `token_exhausted=false`;
- затем два результата отвергались с `typed_candidate_parse_failed:no_explicit_function_family`;
- запуск использовал 7 API-запросов вместо ожидаемых 5.

То есть v0.11.6 уже не позволяла неразобранному кандидату попасть в инструменты, но сам production
контракт всё ещё помещал математический объект внутрь свободного текста. Граница доверия была
строгой, однако находилась слишком поздно.

## Подтверждённая первопричина

```text
LLM JSON был структурирован только снаружи
-> candidate_answer оставался свободным текстом
-> admission должен был заново распознавать математическую нотацию
-> schema-valid ответ мог оказаться typed-invalid
-> роль переходила в fallback/repair
-> лишние API-вызовы и потеря альтернативного кандидата
```

Это не исправлялось добавлением очередного regex: любая новая нотация снова разошлась бы с
исполнителем. Поэтому production-протокол изменён целиком.

## Новый production-путь

```text
DeepSeek
-> task-specific JSON schema
-> Pydantic discriminated candidate
-> deterministic materialization
-> TypedCandidate
-> identity / evidence / tools / ranking / report
```

Для разных задач модель видит только совместимый тип кандидата:

- `find_all` — `integer_set`;
- `optimize_min` / `optimize_max` — `formula`;
- `functional_equation` — `function_family_set`;
- `classify` — конечное множество или структурированная классификация.

У функционального семейства структурно обязательны:

- имя неизвестной функции;
- независимая переменная;
- правая часть формулы;
- список параметров;
- простые числовые ограничения параметров.

`candidate_answer` больше не является production-источником математического объекта. Текстовый
парсер сохранён только как явно включаемый legacy fallback для старого состояния и детерминированных
встроенных кандидатов.

## Политика API-вызовов

Каждая swarm-роль делает ровно один structured вызов. Невалидный результат:

1. записывается в аудит с точной причиной;
2. не ремонтируется отдельным платным запросом;
3. заменяется детерминированным fallback-кандидатом.

Один глобальный repair остаётся допустимым только для несетевого одиночного режима генерации; в
swarm production-пути `allow_repair=False`.

Fake-provider end-to-end тест подтверждает полный бюджет:

```text
problem analysis:  1
strategy selection: 1
swarm roles:        3
revision calls:     0
total:              5
```

## Семантика `linear function`

Конвенция теперь является полем benchmark case и проходит через:

```text
BenchmarkCase
-> ProblemSpec.semantic_conventions
-> ResearchContract.side_conditions
-> problem identity
-> evidence identity
-> deterministic fallback
-> report
```

Поддержаны два явных значения:

- `affine_degree_at_most_one`: линейными считаются `ax+b`, константы исключены;
- `through_origin`: линейными считаются `ax`, поэтому ненулевые константы остаются решениями.

Для циклического функционального уравнения детерминированный fallback теперь выдаёт:

```text
affine:
  g(x)= 2*x^3+c
  g(x)=-2*x^3+c

through_origin:
  g(x)=c, c!=0
  g(x)= 2*x^3+c
  g(x)=-2*x^3+c
```

Если конвенция не задана, система не объявляет полноту и сохраняет неоднозначность в контракте.

## Дополнительный упреждающий аудит

После основного исправления был пройден следующий план исполнения, а не только текущий failing
пример. Найдены и закрыты следующие дефекты.

### 1. Фиксированные параметры не канонизировались

Раньше

```text
g(x)=2*x^3+c*x^2, c=0
```

и

```text
g(x)=2*x^3
```

получали разные identity. Теперь точные равенства и singleton-интервалы (`c>=0`, `c<=0`)
подставляются до identity, side-condition анализа и инструментов. Фиксированный параметр удаляется.

### 2. Фиксированная сетка параметров давала ложный `candidate_invalid`

Сетка `(-3,0,5)` не могла исполнить допустимые ограничения вроде `c>100` или узкого рационального
интервала. Новый sampler строит точные рациональные точки из равенств, границ и исключений,
проверяет весь constraint set и ограничивает декартово произведение детерминированным cap.

### 3. Рациональный residual обрезался до целого

`int(-45/2)` превращал точный ненулевой residual в неверное целое представление. Числовая проверка
теперь остаётся в SymPy exact arithmetic; JSON-witness хранит целые числа как числа, а дроби как
точные строки (`"-45/2"`).

### 4. Constraint-sensitive residual мог дать ложное опровержение

Ненулевое символическое выражение ещё не является контрпримером, когда параметры ограничены.
Например `floor(c)=0` для всех `0<c<1`, хотя формальный residual с `floor(c)` не упрощается глобально
до нуля.

Теперь символический адаптер:

1. принимает `residual=0` как symbolic support;
2. для ненулевого residual ищет точный constraint-satisfying witness;
3. опровергает только при найденном witness;
4. иначе возвращает `UNSUPPORTED`, а не ложное refutation/support.

### 5. Side-condition degeneracy проверялась по одному ограничению

Решение формы `p0=-p1` раньше могло ошибочно считаться совместимым с `p0>0` и `p1>0`, потому что
проверка завершалась на первом символическом неравенстве. Теперь проверяется совместная
satisfiability всей конъюнкции через линейную real-arithmetic проверку SymPy; при недоказуемости
система остаётся консервативной.

### 6. Частично определённые выражения могли маскироваться под `R->R`

Текущий адаптер не умеет доказывать глобальную область определения произвольной формулы. Поэтому
`1/x`, `sqrt(x)`, `log(x)`, `tan(x)` и символические отрицательные/нецелые степени теперь
fail-closed отклоняются как неподтверждённые total real functions. Полиномы и композиции известных
total-real функций (`sin`, `cos`, `exp`, `Abs`, `floor`, `ceiling`) сохраняются.

### 7. Имя неизвестной функции трактовалось как содержательный объект

`h(t)=...` и `g(x)=...` — alpha-renaming одного неизвестного функционального объекта. Имя теперь
нормализуется к binder из исходной задачи, а смешанные имена внутри одного proposal остаются
ошибкой.

### 8. Частично валидный batch терял полезный кандидат

Валидные члены batch теперь сохраняются, rejected members записываются в
`batch_validation_errors`, а structured provenance всех объединённых swarm-источников остаётся в
candidate metadata.

### 9. Empty candidates

Пустое множество целых и пустой набор функциональных семейств являются математическими
кандидатами, а не parse failure. Они исполняются и могут быть опровергнуты или оставить
`candidate_completeness` незакрытым.

### 10. Дублированное поле schema

В legacy `HypothesisProposal` дважды объявлялось `assumptions`. Дубликат удалён; поведение стало
однозначным для schema generation и introspection.

## Проверки v0.11.7

Перед упаковкой выполнено:

```text
focused v0.11.7 regressions: 23 passed
full pytest:                 234 passed, 4 skipped
compileall:                  passed
```

Детерминированный IMO canary-3:

```text
floor-sum:            level 2 / supported / 1 candidate / 2 tools / 0 API
permutation minimum:  level 2 / supported / 1 candidate / 2 tools / 0 API
functional equation: level 4 / unresolved / 1 candidate / 2 tools / 0 API
stop reason: evidence_frontier_saturated for all cases
```

Двухконвенционный functional benchmark:

```text
affine:         cubic families only
through-origin: nonzero constants + cubic families
both:           SYMBOLIC / unresolved / completeness missing
```

Также проверяются wheel, целостность ZIP и тесты из распакованного архива.

## Что версия не заявляет

- Не построен общий completeness prover.
- Не доказаны универсально три IMO-canary задачи.
- Live DeepSeek не вызывался при сборке v0.11.7.
- Настоящий Lean не запускался.
- Ruff отсутствовал в среде сборки; использованы pytest, compileall и archive/wheel checks.
