# Доказательная карта первопричины v0.11.5

## 1. Наблюдение

Live-case v0.11.4 содержал пять гипотез, обозначавших один ответ `{3}`, и десять повторяющихся
проверок. Run accounting показывал семь API requests, 61 078 токенов и завершение по
`duplicate_revision`.

Этого недостаточно, чтобы объявить «плохой dedup» первопричиной. Нужно было проследить владение
идентичностью и evidence через весь pipeline.

## 2. Трассировка по исходникам

До исправления:

- HypothesisEngine строил ключ synthesis-кандидата из сырого `candidate_answer`;
- HypothesisSwarm включал в fingerprint claim, proof route и tests;
- agent revision сравнивал claim, proof route и tests;
- ExperimentRunner не имел semantic evidence ownership;
- iterative loop измерял новизну новым Hypothesis-текстом, а не новым исполняемым действием.

Следовательно один математический объект расщеплялся на несколько состояний ещё до запуска
инструментов. Кэш одного tool result лечил бы только последствие и оставил бы ложную конкуренцию,
лишние revision calls и неверную метрику числа кандидатов.

## 3. Фальсифицируемая гипотеза первопричины

> Если единицей состояния сделать канонический математический кандидат, а прогресс определять
> появлением нового typed action/evidence, то синтаксические варианты должны схлопнуться до одного
> состояния до верификации; повторные tool executions и prose-only revisions должны исчезнуть без
> изменения ответа и уровня evidence.

## 4. Реализация проверки

Добавлены отдельные тесты:

1. `{3}`, `N=3`, `3` получают один identity;
2. `{3}` и `{3,7}` не сталкиваются;
3. эквивалентные логарифмические формулы схлопываются;
4. функциональные семейства с переименованным параметром схлопываются;
5. три swarm-роли сохраняют provenance, но возвращают один semantic candidate;
6. semantic alias повторно использует deterministic evidence без tool execution;
7. synthesis loop останавливается до prose revision, когда typed frontier пуст;
8. provider diagnostic сохраняет logical call context через `asyncio.to_thread`;
9. concurrent swarm получает ровно свою diagnostic record на роль;
10. token-truncated batch принимает только полностью schema-valid members;
11. BOM JSONL и Windows UTF-8 subprocess boundary проходят regression tests.

## 5. Результат контролируемого эксперимента

При одинаковом fake-LLM и одинаковом математическом результате:

```text
v0.11.4 swarm:
  generated=3, dedup=3, hypotheses=4
  tool_calls=8, provider_calls=7
  stop=duplicate_revision

v0.11.5 swarm:
  generated=3, dedup=1, hypotheses=1
  tool_calls=2, provider_calls=5
  stop=evidence_frontier_saturated
```

Ответ `{3}` и оба типа evidence сохранились. Изменились только дублированные состояния и работа,
которая от них зависела. Это подтверждает причинность, а не простую корреляцию с меньшим бюджетом.

## 6. Что не объявлено исправленным

v0.11.5 не закрывает математические completeness obligations. Для трёх canary-задач локальная
система по-прежнему имеет:

- floor-sum: bounded classification и exact candidate sufficiency;
- permutation minimum: bounded exact optimization;
- functional equation: symbolic satisfaction, но не completeness.

`evidence_frontier_saturated` означает: текущая архитектура не имеет нового совместимого typed
действия. Это честная граница, а не доказательство задачи.

Три первоначальных swarm-вызова также не дедуплицируются заранее: их ответы ещё неизвестны. Поэтому
реальный следующий прорыв по качеству потребует typed proof-obligation decomposition и новых
completeness/lower-bound adapters, а не ещё одного увеличения reasoning tokens.

## 7. Дополнительный найденный дефект

Первый вариант per-agent telemetry пытался сопоставлять записи по OS thread id. Это неверно для
DeepSeekProvider: SDK-вызов выполняется в `asyncio.to_thread`, то есть в другом потоке. Ошибка была
обнаружена аналитически до выпуска и подтверждена integration test. Исправление использует
`ContextVar` logical call id, который Python переносит через `asyncio.to_thread`.

## 8. Итоговый статус

Первопричина повторной работы подтверждена одновременно:

- исходниковой трассировкой;
- отрицательными/положительными identity tests;
- controlled before/after experiment;
- полным regression suite;
- deterministic three-case canary.

Ни один процент экономии не использовался как самостоятельное доказательство первопричины.
